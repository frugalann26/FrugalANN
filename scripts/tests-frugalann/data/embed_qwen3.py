#!/usr/bin/env python3
"""Embeds passages with Qwen3-Embedding-8B into shards of 100,000 rows (shard-NNNNN.bf16 and .json)."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

from encode import runs, shards, short_sockets

MODEL = 'Qwen/Qwen3-Embedding-8B'
REVISION = '1d8ad4ca9b3dd8059ad90a75d4983776a23d44af'
VLLM = '0.24.0'
DIM = 4096
MAX_LEN = 4096
SETTINGS = dict(runner='pooling', dtype='bfloat16', max_model_len=MAX_LEN, gpu_memory_utilization=0.85,
                enforce_eager=True, max_num_batched_tokens=8192, enable_prefix_caching=False,
                enable_chunked_prefill=False)


def tokenize(tok, texts, eos):
    ids, cut = [], 0
    for x in tok(texts, add_special_tokens=False, truncation=True, max_length=MAX_LEN)['input_ids']:
        cut += len(x) >= MAX_LEN
        x = list(x[:MAX_LEN - 1])
        if not x or x[-1] != eos:
            x.append(eos)
        ids.append(x)
    return ids, cut


def finite(e):
    bad = ~np.isfinite(e).all(axis=1)
    for j in np.nonzero(bad)[0]:
        v = np.nan_to_num(e[j], nan=0.0, posinf=0.0, neginf=0.0)
        n = float(np.linalg.norm(v))
        e[j] = v / n if n > 0.0 else v
    return int(bad.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--passages', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--shard-rows', type=int, default=100_000)
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--any-vllm', action='store_true', help='run with a vLLM other than %s' % VLLM)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    short_sockets()
    import ml_dtypes
    import vllm
    from transformers import AutoTokenizer
    if vllm.__version__ != VLLM and not a.any_vllm:
        sys.exit('vLLM %s is installed; the corpus was made with %s (--any-vllm to go on)'
                         % (vllm.__version__, VLLM))
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    eos = tok.eos_token_id
    llm = vllm.LLM(model=MODEL, revision=REVISION, tokenizer_revision=REVISION, **SETTINGS)
    llm.embed([{'prompt_token_ids': [eos]}], use_tqdm=False)

    meta = {'model': MODEL, 'revision': REVISION, 'dim': DIM, 'vllm': vllm.__version__, 'settings': SETTINGS,
            'batch': a.batch, 'pooling': 'model default (last token, L2 normalized)', 'instruction': None,
            'truncation': 'first %d tokens, then EOS' % (MAX_LEN - 1), 'store': 'bfloat16, round to nearest even'}
    for shard, rows, texts in shards(a.passages, a.shard_rows):
        path = a.out / ('shard-%05d.bf16' % shard)
        if path.exists() and (a.out / ('shard-%05d.json' % shard)).exists():
            continue
        emb = np.empty((len(texts), DIM), dtype=np.float32)
        cut = fixed = 0
        for b in range(0, len(texts), a.batch):
            ids, c = tokenize(tok, texts[b:b + a.batch], eos)
            outs = llm.embed([{'prompt_token_ids': x} for x in ids], use_tqdm=False)
            e = np.asarray([o.outputs.embedding for o in outs], dtype=np.float32)
            if e.shape != (len(ids), DIM):
                sys.exit('embedding shape %s' % (e.shape,))
            fixed += finite(e)
            emb[b:b + len(ids)] = e
            cut += c
        bits = np.ascontiguousarray(emb.astype(ml_dtypes.bfloat16)).view(np.uint16)
        tmp = path.with_suffix('.partial')
        bits.tofile(tmp)
        os.replace(tmp, path)
        info = dict(meta, shard=shard, rows=runs(rows), count=len(rows), truncated=cut, nonfinite_rows=fixed)
        (a.out / ('shard-%05d.json' % shard)).write_text(json.dumps(info, indent=1))
        print(path, len(rows), 'truncated', cut, flush=True)


if __name__ == '__main__':
    main()
