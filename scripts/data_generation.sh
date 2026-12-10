#!/usr/bin/env bash
# Write the AMSDNN pretraining and evaluation sets.
#
#   NUM_WORKERS=48 bash scripts/data_generation.sh
#   NUM_WORKERS=32 bash scripts/data_generation.sh train
#   NUM_WORKERS=4 bash scripts/data_generation.sh test
#
# Train: lengths 512..3072 step 16, 7500 records each.
# Test: 768 1024 1280 1536 2048 2304 2560 2816 3072, 1500 records each.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

PYTHON_BIN="${PYTHON:-python}"
OUTPUT_DIR="${OUTPUT_DIR:-/home/ps/Desktop/code_repos/wwx/DNN-Signal-Decomposition/dataset/amsdnn_dataset}"
WORKERS="${NUM_WORKERS:-4}"
CONFIG="${ROOT}/src/amsdnn/generator/amsdnn_generator.json"

run_split() {
  local split="$1"
  local samples="$2"
  local seed="$3"
  shift 3
  local -a lengths=("$@")
  "${PYTHON_BIN}" -u src/data_generation.py \
    --only-split "${split}" \
    --samples-per-length "${samples}" \
    --lengths "${lengths[@]}" \
    --base-seed "${seed}" \
    --num-workers "${WORKERS}" \
    --config "${CONFIG}" \
    --output-dir "${OUTPUT_DIR}"
}

train_lengths() {
  local length
  for ((length = 512; length <= 3072; length += 16)); do
    printf '%s\n' "${length}"
  done
}

run_train() {
  mapfile -t grid < <(train_lengths)
  run_split train 6000 42 "${grid[@]}"
}

run_test() {
  local grid=(768 1024 1280 1536 2048 2304 2560 2816 3072)
  run_split test 1500 43 "${grid[@]}"
}

target="${1:-all}"
case "${target}" in
  train) run_train ;;
  test) run_test ;;
  all) run_train; run_test ;;
  *)
    echo "Usage: bash scripts/data_generation.sh [all|train|test]" >&2
    exit 2
    ;;
esac
