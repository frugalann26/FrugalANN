#!/usr/bin/env python3
import argparse
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time

TCK = os.sysconf('SC_CLK_TCK')


def mean(rows):
    if len(rows) < 2:
        return None
    t = [int(r['t_mono_ns']) for r in rows]
    rss = [int(r['VmRSS_kb']) / 1024 ** 2 for r in rows]
    cpu = [int(r['utime_ticks']) + int(r['stime_ticks']) for r in rows]
    seconds = (t[-1] - t[0]) / 1e9
    area = math.fsum((b - a) / 1e9 * (x + y) / 2 for a, b, x, y in zip(t, t[1:], rss, rss[1:]))
    return {'rss_gib': area / seconds, 'max_rss_gib': max(rss), 'cpu_cores': (cpu[-1] - cpu[0]) / TCK / seconds,
            'seconds': seconds, 'samples': len(rows)}


def summary(rows):
    return dict(mean(rows) or {}, search=mean([r for r in rows if r.get('phase') == 'search']))


def read(pid):
    with open('/proc/%d/stat' % pid) as f:
        s = f.read().rsplit(')', 1)[1].split()
    rss = threads = None
    with open('/proc/%d/status' % pid) as f:
        for line in f:
            k, _, v = line.partition(':')
            if k == 'VmRSS':
                rss = int(v.split()[0])
            elif k == 'Threads':
                threads = int(v.split()[0])
    return rss, int(s[11]), int(s[12]), threads


class Phase:
    def __init__(self, workers, rss_kb):
        self.busy, self.rss_kb = max(3.0, min(0.5 * workers, 8.0)), rss_kb
        self.prev, self.start, self.ended, self.dropped, self.rates, self.low = None, None, None, None, [], 0

    def __call__(self, t, rss, cpu, seen):
        cores = None if self.prev is None else (cpu - self.prev[1]) / TCK / (t - self.prev[0])
        self.prev = (t, cpu)
        if self.start is None and cores is not None and rss >= self.rss_kb and cores >= self.busy:
            self.start = t
        if self.start is not None and self.dropped is None and cores is not None:
            if self.ended is None and cores >= self.busy:
                self.rates.append(cores)
            self.low = self.low + 1 if cores < (max(1.5, 0.1 * statistics.median(self.rates)) if self.rates else 1.5) else 0
            if self.low >= 3:
                self.dropped = t
        if self.ended is None and seen:
            self.ended = t
        return 'load' if self.start is None else 'post' if self.ended is not None or self.dropped is not None else 'search'


def run(a, cmd):
    os.makedirs(a.out)
    log = os.path.join(a.out, 'output.log')
    pattern = re.compile(a.search_end, re.M) if a.search_end else None
    phase = Phase(a.search_workers, a.search_rss_kb) if a.search_workers else None
    rows, seen, offset, tail = [], False, 0, ''
    with open(log, 'wb') as out, open(os.path.join(a.out, 'process.tsv'), 'w') as f:
        child = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        f.write('t_mono_ns\tVmRSS_kb\tutime_ticks\tstime_ticks\tthreads\tphase\n')
        while True:
            now = time.monotonic_ns()
            try:
                rss, ut, st, threads = read(child.pid)
            except (OSError, IndexError, ValueError):
                break
            if rss is None:
                break
            if pattern is not None and not seen:
                with open(log, 'rb') as g:
                    g.seek(offset)
                    chunk = g.read(1 << 20)
                offset += len(chunk)
                text = tail + chunk.decode(errors='replace')
                seen, tail = bool(pattern.search(text)), text[-4096:]
            row = {'t_mono_ns': now, 'VmRSS_kb': rss, 'utime_ticks': ut, 'stime_ticks': st, 'threads': threads,
                   'phase': phase(now / 1e9, rss, ut + st, seen) if phase else ''}
            rows.append(row)
            f.write('\t'.join(str(row[k]) for k in row) + '\n')
            time.sleep(max(0.0, a.interval - (time.monotonic_ns() - now) / 1e9))
        rc = child.wait()
    s = dict(summary(rows), rc=rc, command=cmd, interval_s=a.interval, search_workers=a.search_workers,
             search_rss_kb=a.search_rss_kb, search_end=a.search_end)
    with open(os.path.join(a.out, 'summary.json'), 'w') as f:
        json.dump(s, f, indent=1)
    print(json.dumps({k: s[k] for k in ('rss_gib', 'search', 'rc') if k in s}))
    return rc


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--interval', type=float, default=1.0)
    p.add_argument('--search-workers', type=int)
    p.add_argument('--search-rss-kb', type=int, default=12000000)
    p.add_argument('--search-end')
    p.add_argument('--out', required=True)
    p.add_argument('command', nargs=argparse.REMAINDER)
    a = p.parse_args()
    cmd = a.command[1:] if a.command[:1] == ['--'] else a.command
    if not cmd:
        sys.exit('sampler.py: give the command after --')
    return run(a, cmd)


if __name__ == '__main__':
    sys.exit(main())
