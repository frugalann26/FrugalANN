#!/usr/bin/env python3
"""Embeds passages with Harrier-OSS-v1-27B into shards of 1,000,000 rows (shard-NNNNN.bf16 and .json)."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

from encode import runs, shards, short_sockets

MODEL = 'microsoft/harrier-oss-v1-27b'
REVISION = '0c0fc62f6d8af9e8604cb818c412301b103a0093'
VLLM = '0.33.0'
DIM = 5376
MAX_LEN = 4096
SETTINGS = dict(runner='pooling', convert='embed', dtype='bfloat16', max_model_len=MAX_LEN, seed=0,
                gpu_memory_utilization=0.9, max_num_batched_tokens=16384, max_num_seqs=1024,
                enforce_eager=False, enable_prefix_caching=False, enable_chunked_prefill=False)


def tokenize(tok, texts, bos, eos):
    budget = MAX_LEN - 2
    ids, cut = [], 0
    for x in tok(texts, add_special_tokens=False, truncation=True, max_length=budget + 1)['input_ids']:
        cut += len(x) > budget
        ids.append([bos] + list(x[:budget]) + [eos])
    return ids, cut


def to_bf16(x):
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + (((u >> 16) & 1) + 0x7FFF)) >> 16).astype(np.uint16)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--passages', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--shard-rows', type=int, default=1_000_000)
    ap.add_argument('--call', type=int, default=20_000)
    ap.add_argument('--any-vllm', action='store_true', help='run with a vLLM other than %s' % VLLM)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    short_sockets()
    import torch
    import vllm
    from transformers import AutoTokenizer
    if vllm.__version__ != VLLM and not a.any_vllm:
        sys.exit('vLLM %s is installed; the vectors were made with %s (--any-vllm to go on)'
                         % (vllm.__version__, VLLM))
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    tok.truncation_side = 'right'
    bos, eos = tok.bos_token_id, tok.eos_token_id
    llm = vllm.LLM(model=MODEL, revision=REVISION, tokenizer=MODEL, tokenizer_revision=REVISION, **SETTINGS)

    meta = {'model': MODEL, 'revision': REVISION, 'dim': DIM, 'vllm': vllm.__version__, 'settings': SETTINGS,
            'call': a.call, 'pooling': 'model default (last token, L2 normalized)', 'instruction': None,
            'truncation': '[BOS] + first %d tokens + [EOS]' % (MAX_LEN - 2),
            'store': 'bfloat16, round to nearest even; non-finite rows as zeros'}
    for shard, rows, texts in shards(a.passages, a.shard_rows):
        path = a.out / ('shard-%05d.bf16' % shard)
        if path.exists() and (a.out / ('shard-%05d.json' % shard)).exists():
            continue
        bits = np.empty((len(texts), DIM), dtype=np.uint16)
        cut = zeroed = 0
        for b in range(0, len(texts), a.call):
            ids, c = tokenize(tok, texts[b:b + a.call], bos, eos)
            outs = llm.encode([{'prompt_token_ids': x} for x in ids], pooling_task='embed', use_tqdm=False)
            e = torch.stack([o.outputs.data.reshape(-1) for o in outs]).to(torch.float32).cpu().numpy()
            if e.shape != (len(ids), DIM):
                sys.exit('embedding shape %s' % (e.shape,))
            bad = ~np.isfinite(e).all(axis=1)
            e[bad] = 0.0
            zeroed += int(bad.sum())
            bits[b:b + len(ids)] = to_bf16(e)
            cut += c
        tmp = path.with_suffix('.partial')
        bits.tofile(tmp)
        os.replace(tmp, path)
        info = dict(meta, shard=shard, rows=runs(rows), count=len(rows), truncated=cut, nonfinite_rows=zeroed)
        (a.out / ('shard-%05d.json' % shard)).write_text(json.dumps(info, indent=1))
        print(path, len(rows), 'truncated', cut, flush=True)


if __name__ == '__main__':
    main()
