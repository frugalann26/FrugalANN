#!/usr/bin/env python3
import struct
import sys

from table import group, runs, truth, write


def run(d, m):
    gt = truth(m['gt'])
    data = (d / 'out' / 'pool.bin').read_bytes()
    at = n = half_hits = full_hits = half_reads = full_reads = 0
    while at < len(data):
        q, count = struct.unpack_from('<II', data, at)
        ids = struct.unpack_from('<%dI' % (2 * count), data, at + 8)[0::2]
        at += 8 + 8 * count
        half = min(count, max(10, count // 2))
        half_hits += len(gt[q] & set(ids[:half]))
        full_hits += len(gt[q] & set(ids))
        half_reads += half
        full_reads += count
        n += 1
    return {'L': m['L'], 'half_recall': half_hits / (10 * n), 'full_recall': full_hits / (10 * n), 'half_reads': half_reads / n,
            'full_reads': full_reads / n}


def main(out, *dirs):
    rows = group([run(d, m) for d, m in runs(*dirs)], ('L',), ('half_recall', 'full_recall', 'half_reads', 'full_reads'))
    write(out, sorted(rows, key=lambda r: r['L']))


if __name__ == '__main__':
    if len(sys.argv) < 3:
        sys.exit('usage: summarize/candidates.py OUT_TSV RUNS_DIR...')
    main(*sys.argv[1:])
