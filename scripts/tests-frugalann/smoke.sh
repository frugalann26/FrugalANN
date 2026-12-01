#!/usr/bin/env bash
set -euo pipefail
B=$(realpath "${1:?usage: scripts/tests-frugalann/smoke.sh BUILD_DIR/pq}")/tests
W=$(mktemp -d -p "$(dirname "$B")" smoke.XXXXXX)
trap 'rm -rf "$W"' EXIT
python3 - "$W" <<'PY'
import array, random, sys
w, rng = sys.argv[1], random.Random(1)
centers = [[rng.gauss(0, 1) for _ in range(4096)] for _ in range(500)]
x = array.array('f')
for i in range(6100):
    c = centers[(i // 10) % 500] if i < 6000 else centers[(i - 6000) * 5]
    x.extend(v + 0.3 * rng.gauss(0, 1) for v in c)
for name, a, b in (('base', 0, 5000), ('all', 0, 6000), ('queries', 6000, 6100)):
    with open(f'{w}/{name}.bin', 'wb') as f:
        array.array('i', [b - a, 4096]).tofile(f)
        x[a * 4096:b * 4096].tofile(f)
PY
"$B"/utils/compute_groundtruth float l2 "$W"/base.bin "$W"/queries.bin 10 "$W"/gt.bin null
"$B"/build_graph "$W"/base.bin "$W"/g 192 224 256 4 8
mkdir "$W"/f
for s in _vec.index _pq_pivots.bin _pq_compressed.bin; do ln "$W"/g$s "$W"/f/index$s; done
"$B"/build_frugalann "$W"/g_vec.index "$W"/g_pq_pivots.bin "$W"/g_pq_compressed.bin - "$W"/g_disk.index "$W"/f/index \
  pq 1 code_first 8
common=(--index "$W"/f/index --queries "$W"/queries.bin --L 100 --width-cap 32)
"$B"/search_frugalann run "${common[@]}" --gt "$W"/gt.bin --workers 4 --output "$W"/query
"$B"/insert_frugalann grow "${common[@]}" --source "$W"/all.bin --source-header 8 --begin 5000 --count 1000 --step 500 \
  --insert-workers 4 --query-workers 2 --eval-workers 2 --insert-L 224 --prune pq --window-gap-ms 100 --settle-max-ms 10000 \
  --output "$W"/insert
python3 - "$W" <<'PY'
import json, sys
w = sys.argv[1]
q = json.load(open(f'{w}/query/summary.json'))
i = json.load(open(f'{w}/insert/summary.json'))
e = json.load(open(f'{w}/insert/checkpoints/2/eval.json'))
assert q['failed_queries'] == 0 and q['recall10'] >= 0.9, q
assert i['status'] == 'COMPLETE' and i['count'] == 6000 and e['failed'] == 0, (i, e)
print('SMOKE recall10=%.3f qps=%.0f inserts_per_s=%.0f prune=%s' % (q['recall10'], q['qps'], i['inserts_per_s'], i['prune']))
PY
