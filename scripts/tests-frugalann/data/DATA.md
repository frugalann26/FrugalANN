# Data

The experiments read vectors of Wikipedia passages made with two public models. The scripts here
rebuild those vectors from the public passages and models. The small inputs are in `archive/`.

## Sources and licenses

| Input | Identity | License |
|---|---|---|
| Passages | `CohereLabs/wikipedia-2023-11-embed-multilingual-v3`, revision `ade45fb52bd549f5e8c065636fe4160a43c2af36`: "the wikimedia/wikipedia dataset dump from 2023-11-01 from Wikipedia in all 300+ languages", split into passages by Cohere | The dataset card states no license. The text is Wikipedia's: "Most of Wikipedia's text and many of its images are co-licensed under the Creative Commons Attribution-ShareAlike 4.0 International License (CC BY-SA) and the GNU Free Documentation License (GFDL)" (Wikipedia:Copyrights). |
| Qwen3 vectors | `Qwen/Qwen3-Embedding-8B`, revision `1d8ad4ca9b3dd8059ad90a75d4983776a23d44af` | `apache-2.0` (Apache License 2.0) |
| Harrier vectors | `microsoft/harrier-oss-v1-27b`, revision `0c0fc62f6d8af9e8604cb818c412301b103a0093` | `mit` (MIT License) |

## Attribution

The archive (passage list, queries, ground truth, codebooks, centroids) is released under CC BY-SA
4.0. `qwen3/passage_ids.parquet` in the archive lists every corpus row's `_id` in corpus order; the
Harrier passages are its rows [0, 10M) and [100M, 101M). Each passage's Wikipedia URL is the `url` of
the row of the passage dataset with the same `_id`, and `fetch_passages.py` writes that `url`. Changes
to the source: Cohere split the articles into passages; we kept 101,000,000 distinct passages and did
not edit their text.

## Archive

| File | Holds |
|---|---|
| `qwen3/passage_ids.parquet` | the language and dataset `_id` of each of the 101,000,000 corpus rows, in corpus order |
| `qwen3/queries.rows.txt`, `burnin.rows.txt` | the rows of the query block that make the search queries and the burn-in queries |
| `qwen3/queries.fbin`, `burnin.fbin`, `insert_queries.fbin` | the search queries, the burn-in queries and the queries of the insertion runs |
| `qwen3/queries_gt.bin`, `burnin_gt.bin` | the 100 nearest corpus rows of [0, 100M) to each search and burn-in query |
| `qwen3/gt_50000000.bin`, `gt_50100000.bin` | the 10 nearest rows of [0, 50M) and of [0, 50.1M) to each query of the insertion runs |
| `qwen3/gt_growth.tar` | `gt_P.bin`, the 10 nearest rows of [0, P) to each query of the insertion runs, P = 51M, 52M, ..., 100M |
| `qwen3/routing_pq_100m_pivots.bin`, `routing_pq_50m_pivots.bin` | the routing PQ codebooks (256 chunks) of the 100M and 50M indexes |
| `qwen3/centroids16.fbin` | the 16 centroids of the centroid anchor |
| `harrier/queries.rows.txt`, `burnin.rows.txt`, `queries.fbin`, `burnin.fbin`, `queries_gt.bin`, `burnin_gt.bin` | the same for Harrier, over its rows [0, 10M) |
| `harrier/routing_pq_10m_pivots.bin` | the routing PQ codebook of the Harrier index |

## Files that prepare.sh writes

| File (`$DATA/<model>/`) | Rows x dim | Read by |
|---|---|---|
| `qwen3/corpus.bf16` | 101,000,000 x 4096, bfloat16 | the conversions below, the dimension inputs (`index.py dims`) |
| `qwen3/queries_1m.bf16` | 1,000,000 x 4096, bfloat16: the query block | the query conversions, `index.py dims` |
| `qwen3/base100m_vec.index` | rows [0, 100M), float32 | the 100M indexes, the source of the insertion runs |
| `qwen3/base50m_vec.index` | rows [0, 50M), float32 | the 50M indexes of the insertion runs |
| `qwen3/queries.fbin`, `insert_queries.fbin` | 10,000 x 4096 each | as in the archive |
| `qwen3/burnin.fbin` | 5,000 x 4096 | as in the archive |
| `harrier/base10m.bf16`, `base10m_vec.index` | rows [0, 10M) x 5376 | the Harrier indexes |
| `harrier/queries_1m.bf16` | 1,000,000 x 5376, bfloat16: the query block | the query conversions |
| `harrier/queries.fbin` | 10,000 x 5376 | as in the archive |
| `harrier/burnin.fbin` | 5,000 x 5376 | as in the archive |

Rows [100M, 101M) are the query block; the row lists count from its start. The insertion runs
add corpus rows [50M, 50.1M) (mixed workload) and [50M, 100M) (growth) of `base100m_vec.index` in
corpus order.

## Steps

```
cd scripts/tests-frugalann/data
python3 -m venv env && env/bin/pip install -r requirements.txt
python3.12 -m venv enc && enc/bin/pip install -r requirements-qwen3.txt
python3.12 -m venv enc-harrier && enc-harrier/bin/pip install -r requirements-harrier.txt
ARCHIVE=... DATA=... PY=env/bin/python PY_EMBED=enc/bin/python ./prepare.sh qwen3
ARCHIVE=... DATA=... PY=env/bin/python PY_EMBED=enc-harrier/bin/python ./prepare.sh harrier
```

`PY` runs the fetch, the assembly and the conversions; `PY_EMBED` runs the encoder on a GPU. Steps
given after the model (`fetch embed assemble convert queries`, all by default) run alone, and
`WORKERS` (default 16) sets the processes of the conversion. Qwen3 needs about 4.4 TB under `$DATA`
and a GPU with 24 GB; Harrier needs about 0.45 TB and a GPU with about 80 GB. The fetch needs free
space beside its output about the size of the output.
