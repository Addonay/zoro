#!/usr/bin/env bash
# Gap detector for the aspirational examples in this directory.
#
# Each file here uses ONE API that does not exist yet. For every example we
# compile it through the build system and classify the failure:
#   GAP     - still fails on the expected missing API (expected; nothing to do)
#   PROMOTE - now compiles: the API landed, move the example to examples/ and
#             wire it into build.zig like the other examples
#   CHECK   - failed for a different reason: inspect the output manually
#
# Usage: examples/missing/check.sh
set -u
cd "$(dirname "$0")/../.." || exit 1

gap=0
promote=0
check=0

run() {
  local name=$1 needle=$2
  local out status
  out=$(zig build "check-$name" 2>&1)
  status=$?
  if [ "$status" -eq 0 ]; then
    echo "PROMOTE  $name  (compiles now - the API exists?)"
    promote=$((promote + 1))
  elif grep -q -- "$needle" <<<"$out"; then
    echo "GAP      $name  (missing: $needle)"
    gap=$((gap + 1))
  else
    echo "CHECK    $name  (failed without mentioning '$needle')"
    check=$((check + 1))
  fi
}

run missing-ml-gaussian-nb GaussianNB
run missing-ml-dbscan DBSCAN
run missing-ml-one-hot OneHotEncoder
run missing-ml-lasso Lasso
run missing-ml-stratified-kfold StratifiedKFold
run missing-ml-grid-search GridSearchCV
run missing-ml-polynomial PolynomialFeatures
run missing-ml-save-model saveModel
run missing-nn-lstm LSTM
run missing-nn-conv1d Conv1d
run missing-nn-positional-encoding PositionalEncoding
run missing-nn-sequential Sequential
run missing-nn-cross-attention CrossAttention
run missing-nn-optimizer-state saveState
run missing-nn-embedding-bag EmbeddingBag
run missing-gpu-conv2d Conv2d
run missing-gpu-embedding Embedding
run missing-gpu-layer-norm LayerNorm
run missing-core-concat concat
run missing-core-gather gather
run missing-core-pad pad
run missing-core-narrow narrow

echo
echo "gap=$gap promote=$promote check=$check"
[ "$promote" -eq 0 ] && [ "$check" -eq 0 ]
