# Baselines

The compared systems are upstream code at a pinned commit plus the patches below, applied in order. Each folder has
`build.sh` (fetch, patch, build) and `settings.txt` (the run settings and the index layout commands).

    bash odinann/build.sh query|query-io|mixed|mixed-io WORK [THREADS]
    bash gorgeous/build.sh gps|gps-io|sep|sep-io|sep-harrier|sep-trace WORK [THREADS]

- OdinANN: PipeANN, https://github.com/thustorage/PipeANN, commit c13236d5beab2c8a6f77d6af585ce96fd384c6f7 (Apache License 2.0)
- GPS and Sep: Gorgeous, https://github.com/yinpeiqi/Gorgeous, commit 04c8c27d77a19e7751748d4e0ac4ecd2f0fb3e8b (MIT License)
- Build inputs: `PIPEANN_REPO` and `GORGEOUS_REPO` (a clone or a URL to fetch from; GitHub by default), `DEPS_PREFIX` (a
  prefix with `usr/lib/x86_64-linux-gnu` and `usr/include`, for example unpacked .deb files), `TBB_LIBRARY` and
  `BOOST_OPTIONS_LIBRARY` (the library files).
- The `*-io` variants, used for the I/O figures, add the counter patches below and compile with `-DPIPEANN_IO_COUNT`.

## Patches

`odinann/patches`

- `query-01-pq-optimize.patch`: routing PQ distance sum with AVX-512 gathers (`include/adc_kernels.h`), called from `pq_nbr.h`.
- `query-02-search-driver.patch`: the search driver `native_pipeann_sweep.cpp`, built outside the tree with the flags of `search_disk_index`.
- `query-io-01-io-count.patch`: request and byte counters on the io_uring path (`include/utils/io_count.h`).
- `query-io-02-search-driver-io-count.patch`: the driver counts the timed queries only and writes `io-query.json`.
- `mixed-01-pq-optimize.patch`: the gather sum and the delta-prune table kernel behind `-DPIPEANN_PQ_OPTIMIZE`.
- `mixed-02-lock-wait.patch`: lock wait counters of every insertion behind `-DPIPEANN_LOCK_WAIT`.
- `mixed-03-insertion-driver.patch`: the insertion driver `pipeann_growth.cpp` and `growth_core.h`.
- `mixed-04-insertion-driver-lock-wait.patch`: the driver writes the lock wait of every step.
- `mixed-io-01-io-count.patch`: read and write counters on the io_uring path, split by insertion and query.
- `mixed-io-02-insertion-driver-io-count.patch`: the driver writes the counters of every step.
- `layout-01-pipeann.patch`: `tools/layout_pipeann.cpp`, PipeANN's record layout from the graph and the vectors, for any dimension and degree.
- `layout-02-colocated.patch`: `tools/growth_fixture.cpp`, the same layout for the initial index of the mixed workload.

`gorgeous/patches`

- `gps-01-native.patch`: 4 KiB buffer alignment; optional per-query counts after the timed search.
- `sep-01-native.patch`: Sep in the GPS code: graph pages and raw vectors in separate files, raw vectors read after
  traversal, at most as many reranked as the candidate list holds; also the 4 KiB alignment and the optional per-query counts.
- `search-01-pq-optimize.patch`: routing PQ distance sum with AVX-512 gathers (`include/adc_kernels.h`).
- `search-02-pipeann-l2.patch`: raw-vector L2 distance from PipeANN (`src/pipeann_l2.cpp`).
- `recipe-01-portable.patch`: the CMake recipe used in place of upstream's, which needs Intel MKL and the oneTBB
  submodule: it builds the library and `search_disk_index` from the patched source with Gorgeous's Release flags,
  links OpenBLAS through an MKL shim (`compat/mkl.h`) and takes TBB, tcmalloc and libaio from the system.
- `recipe-02-pipeann-l2.patch`: compiles `src/pipeann_l2.cpp` with PipeANN's flags.
- `gps-io-01-io-count.patch`, `sep-io-01-io-count.patch`: request and byte counters on the aio path (adapter `include/aio_count.h`).
- `sep-harrier-01-slot-read.patch`, `sep-harrier-02-slot-vectors.patch`: on Harrier (5,376 dimensions), Sep reads each
  raw vector from a zero-padded 24 KiB slot at 4096 + id * 24576, and `tools/slot_vectors.cpp` writes the vector file in
  that layout.
- `sep-trace-01-candidate-trace.patch`: writes each query's PQ-ordered candidate list before reranking.
- `layout-01-builder.patch`: `tools/layout_builder.cpp`, which writes the replicated graph pages of Gorgeous's `gr_layout`
  step (`scripts/run_benchmark.sh`). A node's page holds its own record, the records of the neighbors that
  `light_graph_replicated_partition` (`graph_partition/include/partitioner.h`) picks, and for GPS the node's vector.
- `layout-02-compact.patch`: `tools/compact_graph_builder.cpp`, the in-memory graph file of the `split_graph` step,
  written as the adjacency records of consecutive node IDs, a given number to a 4 KiB page.
