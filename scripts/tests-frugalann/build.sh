#!/usr/bin/env bash
set -euo pipefail
usage='usage: scripts/tests-frugalann/build.sh BUILD_DIR [THREADS] [PROFILE...]'
build=${1:?$usage}
shift
threads=$(nproc)
if [[ ${1:-} =~ ^[0-9]+$ ]]; then
  threads=$1
  shift
fi
tree=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
ours=(query query-io opt opt-io pq pq-io phases)
theirs=(odinann-query odinann-query-io odinann-mixed odinann-mixed-io gps gps-io sep sep-io sep-harrier sep-trace)
profiles=("$@")
[[ ${#profiles[@]} -gt 0 ]] || profiles=("${ours[@]}" "${theirs[@]}")
mkdir -p "$build"
build=$(cd "$build" && pwd)

opt=-DPIPEANN_PQ_OPTIMIZE
for p in "${profiles[@]}"; do
  io=OFF
  case $p in
    query|query-io) defs="$opt -DREAD_ONLY_TESTS -DNO_MAPPING"; targets=(search_frugalann);;
    opt) defs=$opt; targets=(insert_frugalann search_frugalann build_graph build_frugalann accuracy_frugalann prepare_insert
      compute_groundtruth);;
    opt-io) defs=$opt; targets=(insert_frugalann);;
    pq) defs="$opt -DPIPEANN_PQ_PRUNE"; targets=(insert_frugalann search_frugalann build_graph build_frugalann
      compute_groundtruth);;
    pq-io) defs="$opt -DPIPEANN_PQ_PRUNE"; targets=(insert_frugalann);;
    phases) defs="$opt -DPIPEANN_PHASES"; targets=(insert_frugalann);;
    odinann-*|gps|gps-io|sep|sep-*)
      case $p in
        odinann-query*) driver=native_pipeann_sweep;;
        odinann-mixed*) driver=pipeann_growth;;
        *) driver=search_disk_index;;
      esac
      [[ -x $build/baselines/$p/bin/$driver ]] && { echo "BUILD keep $p"; continue; }
      rm -rf "${build:?}/baselines/$p"
      mkdir -p "$build/baselines"
      if [[ $p == odinann-* ]]; then
        bash "$tree/baselines/odinann/build.sh" "${p#odinann-}" "$build/baselines/$p" "$threads"
      else
        bash "$tree/baselines/gorgeous/build.sh" "$p" "$build/baselines/$p" "$threads"
      fi
      continue;;
    *) echo "unknown profile $p; $usage" >&2; exit 2;;
  esac
  [[ $p == *-io ]] && io=ON
  if [[ ! -f $tree/third_party/liburing/src/liburing.a ]]; then
    (cd "$tree/third_party/liburing" && bash configure && make -j "$threads" -C src) > "$build/liburing.log" 2>&1 ||
      { tail -20 "$build/liburing.log"; exit 4; }
  fi
  CCACHE_DISABLE=1 ADDITIONAL_DEFINITIONS=$defs cmake -S "$tree" -B "$build/$p" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DIO_ENGINE=uring -DPIPEANN_IO_COUNT=$io \
    > "$build/$p-configure.log" 2>&1 || { tail -40 "$build/$p-configure.log"; exit 4; }
  CCACHE_DISABLE=1 ADDITIONAL_DEFINITIONS=$defs cmake --build "$build/$p" --parallel "$threads" --target "${targets[@]}" \
    > "$build/$p-build.log" 2>&1 || { grep -m 20 -n error "$build/$p-build.log"; tail -20 "$build/$p-build.log"; exit 4; }
  echo "BUILD $p: $defs, PIPEANN_IO_COUNT=$io, ${targets[*]}"
done
