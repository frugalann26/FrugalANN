import atexit
import os
import shutil
import tempfile

import pyarrow.parquet as pq


def runs(rows):
    out, start, prev = [], None, None
    for r in rows:
        if start is None:
            start = prev = r
        elif r == prev + 1:
            prev = r
        else:
            out.append([start, prev - start + 1])
            start = prev = r
    if start is not None:
        out.append([start, prev - start + 1])
    return out


def shards(path, size):
    rows, texts, k = [], [], 0
    for b in pq.ParquetFile(path).iter_batches(batch_size=65536, columns=['row', 'text']):
        rows.extend(b.column('row').to_pylist())
        texts.extend(b.column('text').to_pylist())
        while len(rows) >= size:
            yield k, rows[:size], texts[:size]
            rows, texts, k = rows[size:], texts[size:], k + 1
    if rows:
        yield k, rows, texts


def short_sockets():
    # vLLM binds its sockets under VLLM_RPC_BASE_PATH, the temp directory by default; a socket path has at most 107 bytes
    if 'VLLM_RPC_BASE_PATH' not in os.environ:
        d = tempfile.mkdtemp(dir='/tmp')
        atexit.register(shutil.rmtree, d, True)
        os.environ['VLLM_RPC_BASE_PATH'] = d
