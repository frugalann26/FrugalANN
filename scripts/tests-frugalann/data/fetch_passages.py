#!/usr/bin/env python3
"""Reads the text of corpus rows from the Cohere Wikipedia dataset at a fixed revision, in the order selected."""
import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

REPO = 'CohereLabs/wikipedia-2023-11-embed-multilingual-v3'
REVISION = 'ade45fb52bd549f5e8c065636fe4160a43c2af36'
COLUMNS = ['_id', 'url', 'text']
READ = pa.schema([('_id', pa.large_string()), ('url', pa.large_string()), ('text', pa.large_string())])
PART = pa.schema([('pos', pa.int64()), ('id', pa.large_string()), ('url', pa.large_string()),
                  ('text', pa.large_string())])
OUT = pa.schema([('row', pa.int64()), ('id', pa.large_string()), ('url', pa.large_string()),
                 ('text', pa.large_string())])
RANGE = 1 << 20


def read(fs, path):
    for attempt in range(6):
        try:
            return pq.read_table(path, columns=COLUMNS, filesystem=fs).cast(READ)
        except Exception:
            if attempt == 5:
                raise
            time.sleep(10 * (attempt + 1))


def selection(ranges, total):
    rows = np.concatenate([np.arange(*(int(x) for x in r.split(':')), dtype=np.int64) for r in ranges.split(',')])
    if len(rows) == 0 or rows.min() < 0 or rows.max() >= total:
        sys.exit(f'selected rows fall outside the {total} corpus rows')
    if len(np.unique(rows)) != len(rows):
        sys.exit('a corpus row is selected twice')
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--ids', required=True, help='passage_ids.parquet: the language and dataset _id of each corpus row')
    ap.add_argument('--out', required=True, help='parquet file of row, id, url, text; needs about its size free beside it')
    ap.add_argument('--ranges', required=True, help='corpus rows [B, E) as B:E[,B:E...]')
    a = ap.parse_args()

    ids = pq.read_table(a.ids, columns=['lang', '_id'])
    rows = selection(a.ranges, ids.num_rows)
    take = pa.array(rows)
    lang = ids.column('lang').cast(pa.string()).take(take).combine_chunks()
    want = ids.column('_id').cast(pa.large_string()).take(take).combine_chunks()
    del ids
    fs = HfFileSystem()
    with tempfile.TemporaryDirectory(dir=Path(a.out).resolve().parent) as tmp:
        writers = {}
        for L in sorted(pc.unique(lang).to_pylist()):
            at = pc.indices_nonzero(pc.equal(lang, L)).cast(pa.int64())
            pos_of = dict(zip(want.take(at).to_pylist(), at.to_pylist()))
            total = len(pos_of)
            files = sorted(fs.glob(f'datasets/{REPO}@{REVISION}/{L}/*.parquet'))
            if not files:
                sys.exit(f'{L}: no dataset files at revision {REVISION}')
            for path in files:
                t = read(fs, path)
                hit, pos = [], []
                for i, x in enumerate(t.column('_id').to_pylist()):
                    q = pos_of.pop(x, None)
                    if q is not None:
                        hit.append(i)
                        pos.append(q)
                if not hit:
                    continue
                t = t.take(pa.array(hit))
                t = pa.Table.from_arrays([pa.array(pos, pa.int64()), t.column('_id'), t.column('url'),
                                          t.column('text')], schema=PART).sort_by('pos')
                p = t.column('pos').to_numpy()
                for b in np.unique(p // RANGE).tolist():
                    lo, hi = np.searchsorted(p, [b * RANGE, (b + 1) * RANGE])
                    if b not in writers:
                        writers[b] = pq.ParquetWriter(f'{tmp}/{b}.parquet', PART)
                    writers[b].write_table(t.slice(lo, hi - lo))
                if not pos_of:
                    break
            if pos_of:
                sys.exit(f'{L}: {len(pos_of)} passages not found')
            print(L, total, flush=True)
        for w in writers.values():
            w.close()
        n = 0
        with pq.ParquetWriter(a.out, OUT) as out:
            for b in sorted(writers):
                t = pq.read_table(f'{tmp}/{b}.parquet').sort_by('pos')
                p = t.column('pos').to_numpy()
                if not np.array_equal(p, np.arange(b * RANGE, b * RANGE + len(p))):
                    sys.exit(f'missing or repeated passages in output range {b}')
                out.write_table(pa.Table.from_arrays([pa.array(rows[p]), t.column('id'), t.column('url'),
                                                      t.column('text')], schema=OUT))
                n += len(p)
    if n != len(rows):
        sys.exit(f'{n} passages written, {len(rows)} selected')
    print(a.out, n)


if __name__ == '__main__':
    main()
