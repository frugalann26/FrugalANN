#!/usr/bin/env bash
set -euo pipefail
usage='usage: bash build.sh query|query-io|mixed|mixed-io WORK [THREADS]'
variant=${1:?$usage}
work=${2:?$usage}
threads=${3:-$(nproc)}
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=${PIPEANN_REPO:-https://github.com/thustorage/PipeANN.git}
commit=c13236d5beab2c8a6f77d6af585ce96fd384c6f7

# each entry: patch file, directory under WORK (applied with -p1)
query=("query-01-pq-optimize.patch src" "query-02-search-driver.patch driver")
mixed=("mixed-01-pq-optimize.patch src" "mixed-02-lock-wait.patch src" "mixed-03-insertion-driver.patch driver"
       "mixed-04-insertion-driver-lock-wait.patch driver")
case $variant in
  query)    series=("${query[@]}")
            defs='-DREAD_ONLY_TESTS;-DNO_MAPPING'; stock=search_disk_index; prog=native_pipeann_sweep;;
  query-io) series=("${query[@]}" "query-io-01-io-count.patch src" "query-io-02-search-driver-io-count.patch driver")
            defs='-DREAD_ONLY_TESTS;-DNO_MAPPING;-DPIPEANN_IO_COUNT'
            stock=search_disk_index; prog=native_pipeann_sweep;;
  mixed)    series=("${mixed[@]}")
            defs='-DPIPEANN_PQ_OPTIMIZE -DPIPEANN_LOCK_WAIT'; stock=test_insert_search; prog=pipeann_growth;;
  mixed-io) series=("${mixed[@]}" "mixed-io-01-io-count.patch src" "mixed-io-02-insertion-driver-io-count.patch driver")
            defs='-DPIPEANN_PQ_OPTIMIZE -DPIPEANN_LOCK_WAIT -DPIPEANN_IO_COUNT'
            stock=test_insert_search; prog=pipeann_growth;;
  *) echo "$usage" >&2; exit 2;;
esac
series+=("layout-01-pipeann.patch ." "layout-02-colocated.patch .")

[[ ! -e $work ]] || { echo "$work exists" >&2; exit 2; }
mkdir -p "$work/driver" "$work/bin"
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

(cd "$work/src/third_party/liburing" && bash configure && make -j "$threads" -C src) > "$work/liburing.txt" 2>&1 ||
  { echo "the liburing build failed: see $work/liburing.txt" >&2; exit 4; }
ADDITIONAL_DEFINITIONS="$defs" cmake -S "$work/src" -B "$work/build" -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DIO_ENGINE=uring
grep -qx 'IO_ENGINE:STRING=uring' "$work/build/CMakeCache.txt" ||
  { echo "the io_uring probe (it opens an SQPOLL ring) failed; the drivers need IO_ENGINE=uring" >&2; exit 4; }
if [[ $stock == search_disk_index ]]; then
  cmake --build "$work/build" --parallel "$threads" --target search_disk_index
else
  cmake --build "$work/build" --parallel "$threads" --target pipeann test_insert_search
fi
# the driver: the stock target's compile command with the source and object swapped, then its link command
python3 - "$work/build" "$stock" "$work/driver" "$prog" "$work/bin" <<'PY'
import json, os, shlex, subprocess, sys
build, stock, drv, prog, out = sys.argv[1:6]
commands = json.load(open(os.path.join(build, 'compile_commands.json')))
c = next(x for x in commands if x['file'].endswith(f'tests/{stock}.cpp'))
obj, cmd, skip = os.path.join(out, prog + '.o'), [], False
for a in shlex.split(c['command']):
    if skip:
        skip = False
        continue
    if a in ('-o', '-c'):
        cmd += [a, obj if a == '-o' else os.path.join(drv, prog + '.cpp')]
        skip = True
        continue
    cmd.append(a)
if stock == 'test_insert_search':
    cmd.insert(1, '-I' + drv)
print('COMPILE', ' '.join(cmd), flush=True)
subprocess.run(cmd, cwd=c['directory'], check=True)
link_dir = os.path.join(build, 'tests')
link, skip = [], False
for a in shlex.split(open(os.path.join(link_dir, 'CMakeFiles', f'{stock}.dir', 'link.txt')).read().strip()):
    if skip:
        skip = False
        continue
    if a == '-o':
        link += ['-o', os.path.join(out, prog)]
        skip = True
        continue
    link.append(obj if a.endswith(f'{stock}.cpp.o') else a)
print('LINK', ' '.join(link), flush=True)
subprocess.run(link, cwd=link_dir, check=True)
PY
g++ -O3 -std=c++17 "$work/tools/layout_pipeann.cpp" -o "$work/bin/layout_pipeann"
g++ -fopenmp -O3 -DNDEBUG -fPIE -fopenmp-simd -g -march=native -mtune=native -ftree-vectorize -funroll-loops \
  "$work/tools/growth_fixture.cpp" -o "$work/bin/growth_fixture"
echo "built $work/bin"
