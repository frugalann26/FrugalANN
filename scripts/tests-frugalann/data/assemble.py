#!/usr/bin/env python3
"""Joins the shards of embed_qwen3.py or embed_harrier.py into one bfloat16 vector file of corpus rows in order."""
import argparse
import json
import struct
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--shards', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--first', type=int, required=True)
    ap.add_argument('--count', type=int, required=True)
    a = ap.parse_args()
    end = a.first + a.count
    pieces, dim = [], None
    for meta in sorted(a.shards.glob('shard-*.json')):
        info = json.loads(meta.read_text())
        d = int(info['dim'])
        if dim not in (None, d):
            sys.exit('shards of two models in %s' % a.shards)
        dim = d
        local = 0
        for start, n in info['rows']:
            lo, hi = max(start, a.first), min(start + n, end)
            if lo < hi:
                pieces.append((lo, hi, meta.with_suffix('.bf16'), local + lo - start))
            local += n
    pieces.sort()
    at = a.first
    for lo, hi, _, _ in pieces:
        if lo != at:
            sys.exit('corpus row %d is in no shard' % at)
        at = hi
    if at != end:
        sys.exit('corpus row %d is in no shard' % at)
    rb = 2 * dim
    with open(a.out, 'wb') as out:
        out.write(struct.pack('<II', a.count, dim))
        for lo, hi, path, off in pieces:
            with open(path, 'rb') as f:
                f.seek(off * rb)
                left = (hi - lo) * rb
                while left:
                    b = f.read(min(left, 1 << 26))
                    if not b:
                        sys.exit('%s is shorter than its json says' % path)
                    out.write(b)
                    left -= len(b)
    print(a.out, a.count, dim)


if __name__ == '__main__':
    main()
