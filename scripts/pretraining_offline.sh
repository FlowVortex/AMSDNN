#!/usr/bin/env bash
# Pretrain AMSDNN with one process per listed GPU.
#
#   bash scripts/pretraining.sh
#   bash scripts/pretraining.sh --resume checkpoints/amsdnn_YYYYmmddHHMMSS/step-2500
#   bash scripts/pretraining.sh --resume checkpoints/amsdnn_YYYYmmddHHMMSS/step-2500 --weights-only
#
# GPUS is the physical card list. The process count follows that list.
# Batch size is the number of channel rows on each card.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
export CUDA_VISIBLE_DEVICES="${GPUS}"

SWANLAB_API_KEY="${SWANLAB_API_KEY:-}"
export SWANLAB_API_KEY

LEARNING_RATE="${LEARNING_RATE:-3e-5}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-400}"
TEST_BATCH_SIZE="${TEST_BATCH_SIZE:-400}"
LONGEST_LENGTHS="${LONGEST_LENGTHS:-0}"

NUM_TRAINING_STEPS="${NUM_TRAINING_STEPS:-1000000}"
NUM_EVALUATION_STEPS="${NUM_EVALUATION_STEPS:-5000}"
NUM_WARMUP_STEPS="${NUM_WARMUP_STEPS:-2048}"

TIME_LOSS_WEIGHT="${TIME_LOSS_WEIGHT:-1.0}"
MASK_LOSS_WEIGHT="${MASK_LOSS_WEIGHT:-1.0}"
ORDER_LOSS_WEIGHT="${ORDER_LOSS_WEIGHT:-0.1}"
PSD_LOSS_WEIGHT="${PSD_LOSS_WEIGHT:-0.005}"

DATASET="${DATASET:-/home/ps/Desktop/code_repos/wwx/DNN-Signal-Decomposition/dataset/amsdnn_dataset}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/checkpoints}"
PRESET="${PRESET:-amsdnn-small}"
PROJECT_NAME="${PROJECT_NAME:-amsdnn}"
LOGGING="${LOGGING:-swanlab}"
SEED="${SEED:-42}"
NUM_WORKERS="${NUM_WORKERS:-0}"
PYTHON_BIN="${PYTHON:-/home/ps/anaconda3/envs/wwx_cogtime/bin/python}"

RUN_NAME="amsdnn_$(date +%Y%m%d%H%M%S)"
weights_only=0
for ((i = 1; i <= $#; i++)); do
  if [[ "${!i}" == "--weights-only" ]]; then
    weights_only=1
  fi
done
if [[ "${weights_only}" -eq 0 ]]; then
  for ((i = 1; i <= $#; i++)); do
    if [[ "${!i}" == "--resume" ]]; then
      next=$((i + 1))
      resume="${!next}"
      parent="$(basename "$(dirname "${resume}")")"
      if [[ "${parent}" == step-* ]]; then
        RUN_NAME="$(basename "$(dirname "$(dirname "${resume}")")")"
      elif [[ "$(basename "${resume}")" == step-* ]]; then
        RUN_NAME="${parent}"
      else
        RUN_NAME="$(basename "${resume}")"
      fi
    fi
  done
fi

IFS=',' read -r -a gpu_ids <<< "${GPUS}"
GPU_COUNT="${#gpu_ids[@]}"
if [[ "${GPU_COUNT}" -lt 1 ]]; then
  echo "GPUS must list at least one card, for example 0,1" >&2
  exit 2
fi

exec "${PYTHON_BIN}" -m accelerate.commands.launch --num_processes "${GPU_COUNT}" src/pretraining.py \
  --dataset "${DATASET}" \
  --preset "${PRESET}" \
  --learning-rate "${LEARNING_RATE}" \
  --train-batch-size "${TRAIN_BATCH_SIZE}" \
  --test-batch-size "${TEST_BATCH_SIZE}" \
  --num-training-steps "${NUM_TRAINING_STEPS}" \
  --num-evaluation-steps "${NUM_EVALUATION_STEPS}" \
  --num-warmup-steps "${NUM_WARMUP_STEPS}" \
  --time-loss-weight "${TIME_LOSS_WEIGHT}" \
  --mask-loss-weight "${MASK_LOSS_WEIGHT}" \
  --order-loss-weight "${ORDER_LOSS_WEIGHT}" \
  --psd-loss-weight "${PSD_LOSS_WEIGHT}" \
  --output-dir "${OUTPUT_DIR}" \
  --project-name "${PROJECT_NAME}" \
  --run-name "${RUN_NAME}" \
  --logging "${LOGGING}" \
  --seed "${SEED}" \
  --num-workers "${NUM_WORKERS}" \
  --data-type equal_length \
  --longest-lengths "${LONGEST_LENGTHS}" \
  "$@"
