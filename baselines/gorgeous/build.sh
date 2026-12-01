#!/usr/bin/env bash
set -euo pipefail
usage='usage: bash build.sh gps|gps-io|sep|sep-io|sep-harrier|sep-trace WORK [THREADS]'
variant=${1:?$usage}
work=${2:?$usage}
threads=${3:-$(nproc)}
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=${GORGEOUS_REPO:-https://github.com/yinpeiqi/Gorgeous.git}
commit=04c8c27d77a19e7751748d4e0ac4ecd2f0fb3e8b

# each entry: patch file, directory under WORK (applied with -p1)
shared=("search-01-pq-optimize.patch src" "search-02-pipeann-l2.patch src" "recipe-01-portable.patch ."
        "recipe-02-pipeann-l2.patch .")
cxxflags=
case $variant in
  gps)         series=("gps-01-native.patch src" "${shared[@]}");;
  gps-io)      series=("gps-01-native.patch src" "${shared[@]}" "gps-io-01-io-count.patch src")
               cxxflags=-DPIPEANN_IO_COUNT;;
  sep)         series=("sep-01-native.patch src" "${shared[@]}");;
  sep-io)      series=("sep-01-native.patch src" "${shared[@]}" "sep-io-01-io-count.patch src")
               cxxflags=-DPIPEANN_IO_COUNT;;
  sep-harrier) series=("sep-01-native.patch src" "${shared[@]}" "sep-harrier-01-slot-read.patch src"
                       "sep-harrier-02-slot-vectors.patch .");;
  sep-trace)   series=("sep-01-native.patch src" "${shared[@]}" "sep-trace-01-candidate-trace.patch src");;
  *) echo "$usage" >&2; exit 2;;
esac
series+=("layout-01-builder.patch ." "layout-02-compact.patch .")

[[ ! -e $work ]] || { echo "$work exists" >&2; exit 2; }
mkdir -p "$work/bin"
work=$(cd "$work" && pwd)
if [[ -d $repo ]]; then
  git -C "$repo" archive --format=tar --prefix=src/ "$commit" | tar -x -C "$work"
else
  git clone --quiet --bare "$repo" "$work/upstream.git"
  git -C "$work/upstream.git" archive --format=tar --prefix=src/ "$commit" | tar -x -C "$work"
  rm -rf "$work/upstream.git"
fi
for entry in "${series[@]}"; do
  read -r p d <<< "$entry"
  patch -d "$work/$d" -p1 --fuzz=0 --no-backup-if-mismatch --quiet < "$here/patches/$p"
done

deps=${DEPS_PREFIX:-}
lib=$deps/usr/lib/x86_64-linux-gnu
pick() { for f in "$@"; do [[ -e $f ]] && { echo "$f"; return; }; done; true; }
tbb=${TBB_LIBRARY:-$(pick "$lib/libtbb.so" /usr/lib/x86_64-linux-gnu/libtbb.so)}
boost=${BOOST_OPTIONS_LIBRARY:-$(pick "$lib/libboost_program_options.so" \
                                       /usr/lib/x86_64-linux-gnu/libboost_program_options.so)}
[[ -n $tbb && -n $boost ]] || {
  echo "needs libtbb and libboost_program_options (libtbb-dev, libboost-program-options-dev) or DEPS_PREFIX" >&2
  exit 4
}
cmake -S "$work/recipe/portable" -B "$work/build" -DCMAKE_BUILD_TYPE=Release -DGORGEOUS_SOURCE="$work/src" \
  -DDEPS_PREFIX="$deps" -DTBB_LIBRARY="$tbb" -DBOOST_OPTIONS_LIBRARY="$boost" ${cxxflags:+"-DCMAKE_CXX_FLAGS=$cxxflags"}
cmake --build "$work/build" --target search_disk_index -j"$threads"
g++ -O3 -std=c++17 -fopenmp "$work/tools/layout_builder.cpp" -o "$work/bin/layout_builder"
g++ -std=c++17 -O3 "$work/tools/compact_graph_builder.cpp" -o "$work/bin/compact_graph_builder"
if [[ -f $work/tools/slot_vectors.cpp ]]; then
  g++ -O3 -std=c++17 "$work/tools/slot_vectors.cpp" -o "$work/bin/slot_vectors"
fi
cp "$work/build/tests/search_disk_index" "$work/bin/"
echo "built $work/bin"
