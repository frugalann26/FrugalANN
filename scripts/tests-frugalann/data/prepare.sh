#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
model=${1:?usage: prepare.sh qwen3|harrier [fetch|embed|assemble|convert|queries...]}
shift
steps=${*:-fetch embed assemble convert queries}
: "${ARCHIVE:?}" "${DATA:?}" "${PY:=python3}" "${PY_EMBED:=$PY}" "${WORKERS:=16}"
A=$ARCHIVE/$model
for f in "$A"/* "$ARCHIVE"/qwen3/passage_ids.parquet; do cmp -s -n 23 "$f" - <<< 'version https://git-lfs' && { echo "$f is a Git LFS pointer file: run git lfs pull" >&2; exit 1; }; done
D=$DATA/$model
mkdir -p "$D"
has() { [[ " $steps " == *" $1 "* ]]; }
conv() { "$PY" "$here/canonical.py" --workers "$WORKERS" "$@"; }

case $model in
qwen3)
  # rows [0, 100M) are the base set, rows [100M, 101M) the query block
  has fetch && "$PY" "$here/fetch_passages.py" --ids "$A/passage_ids.parquet" --ranges 0:101000000 \
    --out "$D/passages.parquet"
  has embed && "$PY_EMBED" "$here/embed_qwen3.py" --passages "$D/passages.parquet" --out "$D/shards"
  if has assemble; then
    "$PY" "$here/assemble.py" --shards "$D/shards" --first 0 --count 101000000 --out "$D/corpus.bf16"
    "$PY" "$here/assemble.py" --shards "$D/shards" --first 100000000 --count 1000000 --out "$D/queries_1m.bf16"
  fi
  if has convert; then
    conv --src "$D/corpus.bf16" --begin 0 --count 100000000 --layout raw --out "$D/base100m_vec.index"
    conv --src "$D/corpus.bf16" --begin 0 --count 50000000 --layout raw --out "$D/base50m_vec.index"
  fi
  if has queries; then
    # row lists count from the start of the query block
    conv --src "$D/queries_1m.bf16" --rows "$A/queries.rows.txt" --layout fbin --out "$D/queries.fbin"
    conv --src "$D/queries_1m.bf16" --rows "$A/burnin.rows.txt" --layout fbin --out "$D/burnin.fbin"
    conv --src "$D/queries_1m.bf16" --begin 0 --count 10000 --layout fbin --out "$D/insert_queries.fbin"
  fi
  ;;
harrier)
  # rows [0, 10M) are the base set, rows [100M, 101M) the query block
  has fetch && "$PY" "$here/fetch_passages.py" --ids "$ARCHIVE/qwen3/passage_ids.parquet" \
    --ranges 0:10000000,100000000:101000000 --out "$D/passages.parquet"
  has embed && "$PY_EMBED" "$here/embed_harrier.py" --passages "$D/passages.parquet" --out "$D/shards"
  if has assemble; then
    "$PY" "$here/assemble.py" --shards "$D/shards" --first 0 --count 10000000 --out "$D/base10m.bf16"
    "$PY" "$here/assemble.py" --shards "$D/shards" --first 100000000 --count 1000000 --out "$D/queries_1m.bf16"
  fi
  has convert && conv --src "$D/base10m.bf16" --layout raw --out "$D/base10m_vec.index"
  if has queries; then
    conv --src "$D/queries_1m.bf16" --rows "$A/queries.rows.txt" --layout fbin --out "$D/queries.fbin"
    conv --src "$D/queries_1m.bf16" --rows "$A/burnin.rows.txt" --layout fbin --out "$D/burnin.fbin"
  fi
  ;;
*)
  echo "unknown model $model" >&2
  exit 2
  ;;
esac
