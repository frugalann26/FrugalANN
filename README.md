# FrugalANN

FrugalANN is a disk-based vector search system for embeddings of thousands of dimensions that supports concurrent insertion.

This repository is [PipeANN](https://github.com/thustorage/PipeANN) at commit `c13236d` with FrugalANN added on top of
OdinANN's graph traversal and direct insertion. PipeANN's own README is [PIPEANN.md](PIPEANN.md).

| Component (paper) | Code |
|---|---|
| Shadow Store (SHS): compact records, raw vectors in their own file | `include/fold.h`, `src/fold_encode.cpp`, `build_frugalann` |
| PQ-Anchored Refiner (PQAR): residual code from the PQ reconstruction | `include/residual.h`, `include/rotation.h`, `tests/search_core.h` |
| Top-k Resolver (TKR) | `include/resolver/` |
| PQ Pruner (PQP) | `include/pq_prune.h`, `src/update/direct_insert.cpp` |

The experiments (build, indexes, one run script per figure or table) are in `scripts/tests-frugalann/`, and the baselines
(OdinANN, GPS, Sep) are in [`baselines/`](baselines/README.md).

## Requirements

- An x86-64 CPU with AVX-512F and a Linux kernel whose io_uring allows SQPOLL rings.
- GCC, CMake and the libraries that `build.sh build` needs: TBB, Boost program_options, OpenBLAS, tcmalloc, Eigen and
  libaio. On Ubuntu, install `libtbb-dev libboost-program-options-dev libopenblas-dev libgoogle-perftools-dev
  libeigen3-dev libaio-dev`. liburing is vendored.
- `numactl`, which pins the query workers.
- Git LFS, which fetches the small inputs in `scripts/tests-frugalann/data/archive/`.
- Python 3.10 or newer with numpy, pandas and matplotlib for `scripts/tests-frugalann/`
  (`python3 -m venv venv && venv/bin/pip install -r scripts/tests-frugalann/requirements.txt`); run the scripts with that
  interpreter. Data preparation has its own requirements ([DATA.md](scripts/tests-frugalann/data/DATA.md)).
- Tested: Ubuntu 24.04, g++ 13.3.0, CMake 3.28.3 (the measurement server).
- The paper's server: two Intel Xeon Gold 6530 (64 cores, 128 hardware threads) and a 3.84 TB Samsung PM9A3 NVMe SSD. Every
  system ran within 32 GiB of RAM. The experiment scripts drop the page cache, compact memory and run `fstrim` between runs,
  which needs root (passwordless `sudo` by default).
- Storage: a large store holds the vectors and the built indexes, and the SSD under test holds the indexes of the system
  being measured.

| On | Holds | Size (about) |
|---|---|---|
| store, `$DATA` | the Qwen3 vectors that `data/prepare.sh qwen3` writes, its intermediate files included | 4.4 TB |
| store, `$DATA` | the Harrier vectors | 0.45 TB |
| store, `$STORE` | the Qwen3 100M indexes | 5 TB, and 3.3 TB more while its graph is built |
| store, `$STORE` | the Qwen3 50M indexes | 1.2 TB, and 1.6 TB more while its graph is built |
| store, `$STORE` | the Harrier 10M indexes | 1.1 TB, and 0.46 TB more while its graph is built |
| store, `$STORE` | the indexes of the dimension analysis | 0.55 TB, and 0.33 TB more while a graph is built |
| SSD under test, `$WORK` | the staged indexes of one system and the runs | 2.2 TB at most (GPS or Sep on Qwen3 100M) |

## Build

```
scripts/tests-frugalann/build.sh build                  # all profiles and baseline variants
scripts/tests-frugalann/build.sh build 32 query opt     # some profiles, 32 compile jobs
```

`build.sh` configures each profile as a Release build with `-DIO_ENGINE=uring` and passes the definitions below through
PipeANN's `ADDITIONAL_DEFINITIONS`. Binaries go to `build/PROFILE/tests/`, the baselines to `build/baselines/VARIANT/bin/`.
A baseline variant whose driver is already built is not rebuilt.

| Profile | Definitions | Targets | Used for |
|---|---|---|---|
| `query` | `-DPIPEANN_PQ_OPTIMIZE -DREAD_ONLY_TESTS -DNO_MAPPING` | `search_frugalann` | query-only workload |
| `query-io` | `query`, `PIPEANN_IO_COUNT=ON` | `search_frugalann` | query I/O counts |
| `opt` | `-DPIPEANN_PQ_OPTIMIZE` | `insert_frugalann`, `search_frugalann`, the tools | the +VD stage, index building |
| `opt-io` | `opt`, `PIPEANN_IO_COUNT=ON` | `insert_frugalann` | +VD insertion I/O counts |
| `pq` | `-DPIPEANN_PQ_OPTIMIZE -DPIPEANN_PQ_PRUNE` | `insert_frugalann`; for the smoke run `search_frugalann`, `build_graph`, `build_frugalann`, `compute_groundtruth` | insertion from the +PQ pruning stage on, smoke run |
| `pq-io` | `pq`, `PIPEANN_IO_COUNT=ON` | `insert_frugalann` | insertion I/O counts |
| `phases` | `-DPIPEANN_PQ_OPTIMIZE -DPIPEANN_PHASES` | `insert_frugalann` | the raw-read share of insertion (`original_demand.py`) |

The tools are `build_graph`, `build_frugalann`, `prepare_insert`, `accuracy_frugalann` and PipeANN's
`compute_groundtruth`.

The CMake option `FRUGALANN` is on by default. With `-DFRUGALANN=OFF`, the build compiles PipeANN's own lines where
FrugalANN changes them. `PIPEANN_IO_COUNT` (off by default) counts read and write requests and bytes by origin
(insertion, query, other) and by file (raw vectors, codes); `insert_frugalann grow` writes them to `io.tsv` and
`search_frugalann run` to `io-query.json`. A FrugalANN insertion reads one raw vector, in the read-modify-write of its own
slot.

## Getting started

```
scripts/tests-frugalann/build.sh build $(nproc) pq
scripts/tests-frugalann/smoke.sh build/pq
```

The smoke run builds a graph and an index of 5,000 synthetic 4,096-dimensional vectors, runs 100 queries, inserts 1,000 more
vectors with PQ pruning while queries run, and prints `SMOKE recall10=...`. It takes about two minutes. Its work directory is
made inside the build directory and must allow `O_DIRECT` (tmpfs before Linux 6.6 does not).

## Data

[DATA.md](scripts/tests-frugalann/data/DATA.md) lists the sources, licenses and files. The vectors are 100,000,000 Wikipedia
passages encoded by Qwen3-Embedding-8B (4,096 dimensions) and 10,000,000 of them by Harrier-OSS-v1-27B (5,376 dimensions).
`scripts/tests-frugalann/data/prepare.sh` rebuilds them from the public passages and models (GPU). The small inputs (passage
IDs, query row lists, queries, ground truth, routing PQ codebooks, centroids) are in
`scripts/tests-frugalann/data/archive/`. They are stored with Git LFS; `git lfs pull` fetches them. Set `ARCHIVE` to that
directory or link it as `$DATA/archive`.

The archived ground truth, codebooks and centroids belong to the paper's vectors. Re-encoded vectors differ from them by
value. For rebuilt vectors, `index.py gt` recomputes the ground truth files (the 10 nearest rows of each query, exact,
by `prepare_insert gt`) into `$DATA`, where the scripts look before the archive.

## Indexes

```
scripts/tests-frugalann/index.py qwen3-100m qwen3-50m harrier-10m dims growth-gt
```

builds the indexes into `$STORE/DATASET/NAME`:

- the graph, with `build_graph` (PipeANN's Vamana with R 192, build L 224 and alpha 1.2), and its routing PQ codes from
  the archived codebook
- the OdinANN, GPS and Sep layouts described in `baselines/*/settings.txt`
- FrugalANN's indexes with 1-bit codes: `frugalann-pq` is the full system, `frugalann-centroid` uses the centroid anchor
  for the ablation stages before +PQAR, and `frugalann-separate` keeps the codes in a separate file

The indexes link to the raw vector files in `$DATA`, and the SSD usage of each one goes into the resource table. `dims`
builds the indexes of the dimension analysis from the first D elements of 10M Qwen3 vectors, normalized, and writes the
matching queries and ground truth to `$DATA/dims-dD`. `growth-gt` unpacks the ground truth of the graph quality
experiment. With rebuilt vectors, run `gt` instead (see [Data](#data)). Steps whose output already exists are skipped.

`index.py` needs the full build and reads `DATA`, `STORE` and `WORK`. `THREADS` sets the number of build threads (all
CPUs by default), and `GRAPH_GIB` the RAM budget of `build_graph` in GiB (default 100).

## Experiments

`l_search.py` runs first: it writes `$OUT/data/selected-l.tsv`, and the run scripts take its L for Recall@10 0.90 in place
of the paper's L. The L is the smallest in steps of ten whose Recall@10 at 64 query workers reaches the target, on the
initial 50M index for the mixed workload; the dimension analysis takes the smallest in steps of one, and a fixed-depth
stage reads half of its L.

Each run script in the table below runs the measurements of one figure or table, summarizes them into `$OUT/data/*.tsv`
and draws `$OUT/figures/fig-*.pdf`. A run is the directory `$WORK/runs/GROUP/NAME`; a run whose `rc` is 0 is not
repeated, so the scripts share runs and can be resumed. A script takes no arguments; the variables below set it up.

| Variable | Default | Meaning |
|---|---|---|
| `DATA` | (required) | the vectors and queries of `data/prepare.sh`, on the store |
| `ARCHIVE` | `$DATA/archive` | the small inputs, `scripts/tests-frugalann/data/archive/` or a link to it |
| `STORE` | `$DATA/index` | the indexes of `index.py`, on the store |
| `WORK` | (required) | the staged indexes and the runs, on the SSD under test |
| `OUT` | `$WORK/out` | summaries and figures |
| `BUILD` | `build` | the output of `build.sh` |
| `CPU_ORDER` | `0-31,64-95,32-63,96-127` | CPU list; T workers run on its first T CPUs |
| `NUMA` | `0,1` | NUMA nodes whose memory is interleaved for up to 64 workers |
| `NUMA_ABOVE_64` | `0,1,2,3` | the same above 64 workers |
| `RESET` | drop caches and compact memory | command run before every process |
| `TRIM` | `sudo -n fstrim -v` | command run on `WORK` before every insertion run |
| `QUIET_S` | `60` | after the trim, the wait until the SSD writes nothing for this many seconds (0: none) |
| `REPS` | the script's | repetitions per configuration |
| `DRY` | unset | `1` prints the commands and runs nothing |

The defaults of `CPU_ORDER` and `NUMA` fit the paper's server: CPUs n and n+64 are the two threads of one core, CPUs 0-31
and 64-95 are socket 0, and NUMA nodes 0-1 are socket 0 and 2-3 socket 1. On another machine, list the CPUs in the order
the workers should take them, set `NUMA` to the nodes of the first 64 and `NUMA_ABOVE_64` to the nodes of all of them.

Staging: before the first run of a system in a script, the script copies that system's indexes from `$STORE` to
`$WORK/index` with the files they link to, the raw vectors included, after removing the indexes of any other system. The
script removes the staged indexes when it ends. Every run reads its index and raw vectors from the SSD under test; queries,
ground truth and the source vectors of the insertion runs stay on the store. A system on Qwen3 100M copies about 2 TB,
about an hour at 0.5 GB/s; the times below include it.

Query runs: one untimed burn-in process per system and script on 5,000 other queries (the dimension runs have none). GPS
and Sep above 64 workers need `fs.aio-max-nr` of 1,024 per worker.

| Run script | In the paper | Measures | Time (about) |
|---|---|---|---|
| `dims.py` | Figure 2, numbers in Section 3.1 (`text-numbers.txt`) | OdinANN's query throughput and read size per expansion at 256 to 4,096 dimensions | 45 min |
| `baseline_io.py` | Figure 3 | reads per query by kind and throughput of OdinANN, GPS and Sep | 4 h |
| `original_demand.py` | Figure 4 | Sep's Recall@10 reranking half or all candidates; the raw-read share of insertion | 3 h |
| `query_performance.py` | Figure 8 | throughput and latency, 8 to 128 query workers | 6 h |
| `insertion_performance.py` | Figure 9 | insertion and concurrent queries | 3.5 h |
| `query_recall.py` | Figure 10 | throughput against recall, Qwen3 and Harrier | 14 h |
| `original_io.py` | Figure 11 | query I/O | 5 h |
| `insertion_io.py` | Figure 12 | insertion I/O | 3.5 h |
| `accuracy_model.py` | Figure 13, numbers in Sections 5.5 and 5.6 (`text-numbers.txt`) | distance-estimation accuracy, initial interval failures, the fixed-depth comparison (FP64 diagnostic) | 2 h |
| `delta_sensitivity.py` | Figure 14 | throughput, raw-vector reads and selection errors at four values of delta | 2 h |
| `pruning_comparison.py` | Figure 15 | the L that PQ pruning needs relative to raw-vector pruning while 50M grows to 100M | 3 days |
| `query_ablation.py` | Figure 16, Section 5.8 | query-only ablation and the code placement comparison | 4 h |
| `insertion_ablation.py` | Figure 17 | mixed-workload ablation | 9.5 h |
| `resource_overhead.py` | Table 1 | memory, SSD and CPU usage (from the runs above) | 1 min |

| Configuration (`config`) | Index | Search |
|---|---|---|
| OdinANN, GPS, Sep (`odinann`, `gps`, `sep`) | `odinann`, `gps`, `sep` | L 90, 110, 170 (mixed workload: OdinANN L 100) |
| +VD (`vd`) | `frugalann-centroid` | L 170, fixed-depth 85, PQ estimate (mixed: L 190, depth 95, raw-vector pruning) |
| +PQ pruning (`pq`) | `frugalann-centroid` | as +VD, PQ pruning |
| +CP (`cp`) | `frugalann-centroid` | L 90, fixed-depth 45, refined estimate (mixed: L 100, depth 50) |
| +TKR (`tkr`) | `frugalann-centroid` | L 90, Top-k Resolver (mixed: L 100) |
| +PQAR, FrugalANN (`frugalann`) | `frugalann-pq` | L 90, Top-k Resolver, delta 1e-3 (mixed: L 100) |
| codes in a separate file (`separate`) | `frugalann-separate` | L 90, Top-k Resolver, delta 1e-3 |

`summarize/` holds one summarizer per kind of measurement (`query.py`, `mixed.py`, `io.py`, `phases.py`, `candidates.py`,
`growth.py`, `footprint.py`) and `plotting/` one module per figure, the resource table and the numbers in the text. Where a
configuration repeats, a summarizer writes the mean over its runs. Insertion I/O per insertion is the sum over the step
rows of `io.tsv` divided by the insertions, and query I/O per query is the timed window of `io-query.json` divided by the
queries. A raw-vector read is a read of the raw vector file for FrugalANN, every read for OdinANN, whose records hold the
vectors, every graph and reranking read for GPS and every reranking read for Sep. The read size per expansion is the length
of OdinANN's read of one record (`record_request_bytes` in its `summary.json`).

## Tools

| Command | Does |
|---|---|
| `build_graph DATA.fbin PREFIX R L PQ_BYTES RAM_GIB THREADS` | PipeANN's Vamana graph; the records hold no vectors, `PREFIX_vec.index` holds them |
| `build_frugalann RAW PQ_PIVOTS PQ_CODES CENTROIDS\|- GRAPH OUT pq\|centroid BITS code_first\|adjacency_first [THREADS]` | FrugalANN's index from a graph |
| `build_frugalann codes INDEX GRAPH OUT`, `slots ROWS GRAPH OUT`, `pq ROWS.fbin PIVOTS OUT_CODES` | separate code file; raw vector file in slots; PQ codes from a codebook |
| `search_frugalann run --index P --queries F --L L --width-cap 32 --output DIR [--gt F] [--workers N] [--rerank resolver\|fixed-depth --depth D --estimate refined\|pq] [--delta X] [--write-pools 1]` | timed queries; `summary.json`, `queries.tsv` |
| `insert_frugalann grow --index P --queries F --L L --width-cap 32 --source F --begin ROW --count N --insert-L L --output DIR [--prune raw\|pq] ...`, `insert_frugalann eval ...` | insertion with concurrent queries (`--query-workers 0`: none); writes into `--index` |
| `prepare_insert rows-bin\|gt ... [--dim D]` | rows of a raw vector file as fbin, the ground truth of prefixes |
| `accuracy_frugalann run --index P --queries F --centroids F --pools F --operands F --output DIR` | FP64 diagnostic of captured pools; `accuracy.py DIR OUT` makes the tables of the accuracy figure |

## Names

| Code | Paper |
|---|---|
| split records, `PREFIX_vec.index` | Vector Detachment (VD) |
| layout `piggyback` / `separate` | Code Piggybacking (CP) / codes in a separate file |
| anchor `pq` / `centroid` | PQ-Anchored Refiner (PQAR, PQ Anchoring) / RaBitQ's reference, the closest of 16 centroids |
| `--rerank resolver` / `fixed-depth` | Top-k Resolver (TKR, Top-k Resolution) / fixed-depth reranking |
| `--estimate refined` / `pq` | refined distance from the residual code / PQ distance |
| `--prune pq` / `raw` | PQ Pruner (PQP, `PQ` in the graph quality figure) / OdinANN's raw-vector pruning (`Raw` there) |
| workers, `--insert-width`, `--width-cap` | query and insertion workers, insertion beam width, cap of the query beam width |

## Changes to PipeANN code paths

With `FRUGALANN=ON`, the build also changes PipeANN's own code in the places below. The baselines are built without these
changes.

1. Ring slot retire: pipe search drops the unexpanded node of a ring slot before reusing the slot, which fixes a crash at
   large L (`src/search/pipe_search_common.h`).
2. Page cache: a page a writer put after a reader's lookup is not overwritten by the read image, a cache hit records its
   page reference, and the background write is always handed off, which fixes stale pages and lost writes
   (`include/utils/page_cache.h`, `src/utils/linux_aligned_file_reader.cpp`, `src/update/direct_insert.cpp`).
3. Insert page buffers are zero-filled (`src/update/direct_insert.cpp`).
4. The id and location maps are checked and grown under their lock, which fixes a crash under concurrent insertion
   (`src/ssd_index.cpp`).
5. Routing PQ distances round each product before the sum (`include/nbr/pq_table.h`).
6. The index header has 13 or 14 fields when FrugalANN's fields are set and PipeANN's 9 otherwise
   (`include/ssd_index_defs.h`).
7. The PQ code array is reserved before loading and can be sized for the final row count (`include/nbr/pq_nbr.h`).
8. Searches and updates that read vectors from records stop on an index whose records hold none (`include/ssd_index.h`).

## Formats and limits

- `--margin M` (default 1e-5): added to both half-widths of every distance interval of the Top-k Resolver.
- `PREFIX_vec.index`: a 4 KiB header, then the vector of point i at 4096 + i * slot, where slot is 4D bytes rounded up to a
  multiple of 4 KiB (16 KiB at 4,096 dimensions, 24 KiB at 5,376) and padded with zeros. `build_frugalann slots` writes it
  from a file of rows. `requested_bytes.raw` in the search summary is the raw reads times the slot.
- Insertion takes 4,096-dimensional vectors in the piggyback layout. The Top-k Resolver returns the top 10 of a pool of at
  most 10,000 candidates. Records have degree 192, and the centroid anchor uses 16 centroids.

## License

Apache License 2.0 ([LICENSE](LICENSE)), as PipeANN. [NOTICE.txt](NOTICE.txt) carries PipeANN's attributions and
FrugalANN's. The data is released under CC BY-SA 4.0, as described under
[Attribution](scripts/tests-frugalann/data/DATA.md#attribution) in DATA.md.
