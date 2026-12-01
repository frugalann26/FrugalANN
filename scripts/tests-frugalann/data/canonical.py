#!/usr/bin/env python3
"""Converts a bfloat16 vector file (u32 rows, u32 dim, the rows) to float32 rows of unit norm."""
import argparse
import os
import struct
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

PAGE = 4096
CHUNK = 4096


def raw_header(n, d):
    # nr 13, nc 1: rows, dim, entry 0, row bytes, 0, rows, 0, dim - 1, 0, split 1, dim, 0, 0
    fields = (n, d, 0, 4 * d, 0, n, 0, d - 1, 0, 1, d, 0, 0)
    return struct.pack('<II13Q', 13, 1, *fields).ljust(PAGE, b'\0')


def normalize(bits):
    # the sum of squares in index order in double, one rounding of x / norm to float32: the same bytes on every machine
    x = (bits.astype(np.uint32) << 16).view(np.float32)
    xd = np.ascontiguousarray(x.astype(np.float64).T)
    s = np.zeros(xd.shape[1], dtype=np.float64)
    for col in xd:
        s += col * col
    nrm = np.sqrt(s)
    ok = nrm > 0.0
    out = x.copy()
    out[ok] = (x[ok].astype(np.float64) / nrm[ok, None]).astype(np.float32)
    return out


def read_rows(fd, dim, rows):
    out = np.empty((len(rows), dim), dtype=np.uint16)
    rb = 2 * dim
    i = 0
    while i < len(rows):
        j = i + 1
        while j < len(rows) and rows[j] == rows[j - 1] + 1 and j - i < CHUNK:
            j += 1
        b = os.pread(fd, (j - i) * rb, 8 + int(rows[i]) * rb)
        if len(b) != (j - i) * rb:
            sys.exit('short read at row %d' % rows[i])
        out[i:j] = np.frombuffer(b, dtype='<u2').reshape(j - i, dim)
        i = j
    return out


def work(task):
    src, dst, dim, keep, rows, out_row, data_off = task
    fd = os.open(src, os.O_RDONLY)
    try:
        bits = read_rows(fd, dim, rows)[:, :keep]
    finally:
        os.close(fd)
    x = normalize(bits)
    fd = os.open(dst, os.O_WRONLY)
    try:
        os.pwrite(fd, x.astype('<f4').tobytes(), data_off + out_row * keep * 4)
    finally:
        os.close(fd)
    return len(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--src', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--layout', choices=('raw', 'fbin'), required=True,
                    help='raw: a 4096-byte metadata page, then row r at 4096 + r * 4 * dim; fbin: u32 rows, u32 dim, the rows')
    ap.add_argument('--begin', type=int, default=0, help='rows [BEGIN, BEGIN + COUNT)')
    ap.add_argument('--count', type=int)
    ap.add_argument('--rows', help='file with one row number, counted from --begin, per line (in file order)')
    ap.add_argument('--dim', type=int, help='keep the first DIM elements of each row before the scaling')
    ap.add_argument('--workers', type=int, default=min(16, os.cpu_count() or 1))
    a = ap.parse_args()

    with open(a.src, 'rb') as f:
        n_src, dim = struct.unpack('<II', f.read(8))
    if os.path.getsize(a.src) != 8 + n_src * dim * 2:
        sys.exit('%s: size does not match its header (%d rows, dim %d)' % (a.src, n_src, dim))
    if a.rows:
        rel = np.loadtxt(a.rows, dtype=np.int64, ndmin=1)
        rows = a.begin + rel
    else:
        count = a.count if a.count is not None else n_src - a.begin
        rows = np.arange(a.begin, a.begin + count, dtype=np.int64)
    if len(rows) == 0 or rows.min() < 0 or rows.max() >= n_src:
        sys.exit('selected rows fall outside the %d rows of %s' % (n_src, a.src))
    n = len(rows)
    keep = a.dim or dim
    if not 1 <= keep <= dim:
        sys.exit('--dim %d is outside [1, %d]' % (keep, dim))

    if a.layout == 'raw':
        head = raw_header(n, keep)
        data_off = PAGE
    else:
        head = struct.pack('<II', n, keep)
        data_off = 8
    with open(a.out, 'wb') as f:
        f.write(head)
        f.truncate(data_off + n * keep * 4)

    tasks = [(a.src, a.out, dim, keep, rows[i:i + CHUNK], i, data_off) for i in range(0, n, CHUNK)]
    with ProcessPoolExecutor(max(1, a.workers)) as ex:
        done = sum(ex.map(work, tasks))
    print('%s rows=%d dim=%d layout=%s' % (a.out, done, keep, a.layout))


if __name__ == '__main__':
    main()
