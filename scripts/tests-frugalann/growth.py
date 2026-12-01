#!/usr/bin/env python3
import argparse
import json
import os
import struct
import subprocess
import sys
import time
from fractions import Fraction

EVAL = ('--index', '--queries', '--query-begin', '--query-limit', '--centroids', '--margin', '--delta', '--width-cap',
        '--rerank', '--depth', '--estimate')


def fraction(text):
    f = Fraction(str(text))
    if not 0 < f < 1:
        raise ValueError('target %r' % text)
    return f


class Evals:
    def __init__(self, fn, lo, hi):
        self.fn, self.lo, self.hi, self.by, self.order = fn, lo, hi, {}, []

    def met(self, L, t):
        if not self.lo <= L <= self.hi:
            raise ValueError('L %d outside [%d, %d]' % (L, self.lo, self.hi))
        if L not in self.by:
            self.by[L] = dict(self.fn(L), L=L)
            self.order.append(L)
        r = self.by[L]
        return r['hits'] * t.denominator >= t.numerator * 10 * r['queries']


def unit_step(ev, t, L, cap):
    tested = [L]
    if ev.met(L, t):
        last = L
        while True:
            if L - 1 < ev.lo:
                return last, 'AT_MIN', tested
            if len(tested) >= cap:
                return None, 'CAP', tested
            L -= 1
            tested.append(L)
            if not ev.met(L, t):
                return last, 'OK', tested
            last = L
    while True:
        if L + 1 > ev.hi:
            return None, 'NOT_REACHED', tested
        if len(tested) >= cap:
            return None, 'CAP', tested
        L += 1
        tested.append(L)
        if ev.met(L, t):
            return L, 'OK', tested


def bracket(ev, t, L, step, cap):
    up = [L]
    if not ev.met(L, t):
        while True:
            if L + step > ev.hi:
                return None, 'NOT_REACHED', up
            if len(up) >= cap:
                return None, 'CAP', up
            L += step
            up.append(L)
            if ev.met(L, t):
                break
    star, status, tested = unit_step(ev, t, L, max(1, cap - len(up) + 1))
    return star, status, up[:-1] + tested


def search(ev, targets, start, a):
    out = {}
    for i, (t, f) in enumerate(targets):
        if start is not None:
            r = unit_step(ev, f, start[t], a.max_evals)
        elif i == 0:
            r = unit_step(ev, f, a.start_L, a.max_evals)
        else:
            r = bracket(ev, f, nxt(out[targets[i - 1][0]]), a.bracket_step, a.max_evals)
        out[t] = dict(zip(('L', 'status', 'tested'), r))
    return out


def nxt(r):
    return r['L'] if r['L'] is not None else r['tested'][-1]


def truth(path):
    with open(path, 'rb') as f:
        n, k = struct.unpack('<ii', f.read(8))
        ids = struct.unpack('<%dI' % (n * k), f.read(4 * n * k))
    return [set(ids[i * k:i * k + 10]) for i in range(n)]


def score(d, gt):
    with open(os.path.join(d, 'eval.json')) as f:
        e = json.load(f)
    if e['failed'] != 0:
        raise RuntimeError('%s: %d failed queries' % (d, e['failed']))
    hits = n = 0
    with open(os.path.join(d, 'returned_tags.tsv')) as f:
        next(f)
        for line in f:
            row, _, tags = line.rstrip('\n').partition('\t')
            hits += len(gt[int(row)] & {int(x) for x in tags.split(';')[:10] if x})
            n += 1
    return {'hits': hits, 'queries': n, 'recall10': hits / (10.0 * n), 'wall_s': e['wall_s']}


def command(d, n, text, proc):
    with open(os.path.join(d, 'cmd-%d.partial' % n), 'w') as f:
        f.write(text + '\n')
    os.rename(os.path.join(d, 'cmd-%d.partial' % n), os.path.join(d, 'cmd-%d' % n))
    done = os.path.join(d, 'done-%d' % n)
    while not os.path.isfile(done):
        if proc.poll() is not None:
            raise RuntimeError('grow ended with %s while %s waited' % (proc.returncode, text))
        time.sleep(0.05)
    with open(done) as f:
        kv = dict(x.split('=', 1) for x in f.read().split() if '=' in x)
    if kv.get('status') != 'OK' or kv.get('n') != str(n):
        raise RuntimeError('%s answered %s' % (text, kv))
    return kv


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--gt-dir', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--targets', default='0.90,0.95')
    p.add_argument('--start-L', type=int, default=100)
    p.add_argument('--bracket-step', type=int, default=10)
    p.add_argument('--L-min', type=int, default=10)
    p.add_argument('--L-max', type=int, default=4096)
    p.add_argument('--max-evals', type=int, default=60)
    p.add_argument('grow', nargs=argparse.REMAINDER)
    a = p.parse_args()
    grow = a.grow[1:] if a.grow[:1] == ['--'] else a.grow
    if len(grow) < 2 or grow[1] != 'grow' or len(grow) % 2:
        sys.exit('growth.py: give the insert_frugalann grow command after --')
    o = dict(zip(grow[2::2], grow[3::2]))
    if '--pause-dir' not in o or '--pause-steps' not in o:
        sys.exit('growth.py: the grow command takes --pause-dir and --pause-steps')
    targets = [(t, fraction(t)) for t in a.targets.split(',')]
    with open(o['--index'] + '.frugalann.json') as f:
        n0 = json.load(f)['npoints']
    if int(o.get('--begin', -1)) != n0:
        sys.exit('growth.py: --begin is not the index point count %d' % n0)
    os.makedirs(a.out)
    os.makedirs(o['--pause-dir'], exist_ok=True)
    workers = o.get('--eval-workers', o.get('--query-workers', '64'))
    base = [grow[0], 'eval'] + [x for k in EVAL if k in o for x in (k, o[k])] + [
        '--eval-workers', workers if workers != '0' else '64']
    gt, result = {}, {'targets': [t for t, _ in targets], 'grow': grow, 'checkpoints': []}

    def truth_of(points):
        if points not in gt:
            gt.clear()
            gt[points] = truth(os.path.join(a.gt_dir, 'gt_%d.bin' % points))
        return gt[points]

    def save(step, points, ev, found):
        result['checkpoints'].append({'step': step, 'points': points, 'lsearch': found,
                                      'evaluations': [ev.by[L] for L in ev.order]})
        with open(os.path.join(a.out, 'growth.json'), 'w') as f:
            json.dump(result, f, indent=1)
        print('GROWTH step=%d points=%d %s' % (step, points, ' '.join(
            '%s:L=%s(%s)' % (t, r['L'], r['status']) for t, r in found.items())), flush=True)

    def ckpt0(L):
        d = os.path.join(a.out, 'k0', 'L%d' % L)
        os.makedirs(os.path.dirname(d), exist_ok=True)
        with open(d + '.log', 'w') as log:
            subprocess.run(base + ['--L', str(L), '--output', d], stdout=log, stderr=subprocess.STDOUT, check=True)
        return score(d, truth_of(n0))

    ev = Evals(ckpt0, a.L_min, a.L_max)
    found = search(ev, targets, None, a)
    save(0, n0, ev, found)
    with open(os.path.join(a.out, 'grow.log'), 'w') as log:
        proc = subprocess.Popen(grow, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        try:
            for step in sorted(int(s) for s in o['--pause-steps'].split(',') if s):
                d = os.path.join(o['--pause-dir'], 'k%d' % step)
                while not os.path.isfile(os.path.join(d, 'PAUSED')):
                    if proc.poll() is not None:
                        raise RuntimeError('grow ended with %s before step %d' % (proc.returncode, step))
                    time.sleep(1)
                with open(os.path.join(d, 'PAUSED')) as f:
                    kv = dict(x.split('=', 1) for x in f.read().split())
                count, n = int(kv['count']), [0]

                def pause_eval(L):
                    n[0] += 1
                    out = os.path.join(a.out, 'k%d' % step, 'L%d' % L)
                    command(d, n[0], 'eval %d %s' % (L, out), proc)
                    return score(out, truth_of(count))

                ev = Evals(pause_eval, a.L_min, a.L_max)
                found = search(ev, targets, {t: nxt(r) for t, r in found.items()}, a)
                n[0] += 1
                command(d, n[0], 'resume', proc)
                save(step, count, ev, found)
            result['grow_rc'] = proc.wait()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    with open(os.path.join(a.out, 'growth.json'), 'w') as f:
        json.dump(result, f, indent=1)
    if result['grow_rc'] != 0:
        sys.exit('growth.py: grow ended with %d' % result['grow_rc'])


if __name__ == '__main__':
    main()
