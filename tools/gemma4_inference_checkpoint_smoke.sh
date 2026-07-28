#!/usr/bin/env bash
set -euo pipefail

MODEL_DIR=${1:-"${MODEL_DIR:-experiments/gemma-4-E2B-it}"}
TOKENS=${2:-"2,3,4"}
MAX_NEW=${3:-2}

if [[ ! -f "${MODEL_DIR}/model.safetensors" || ! -f "${MODEL_DIR}/config.json" ]]; then
  echo "Missing model files in ${MODEL_DIR}" >&2
  exit 1
fi

echo "[1/3] running smoke forward+generate: tokens=${TOKENS} max_new=${MAX_NEW}"
cargo run --release --example gemma4_generate -- "${MODEL_DIR}" "${TOKENS}" "${MAX_NEW}"

echo "[2/3] running ignored checkpoint integration tests"
cargo test --test gemma4_generation_tests -- --ignored test_downloaded_gemma4_checkpoint_forward_and_generate
echo "[3/3] running reference snapshot test"
cargo test --test gemma4_generation_tests -- --ignored test_downloaded_gemma4_checkpoint_reference_top1_token test_downloaded_gemma4_checkpoint_reference_continuation_token test_downloaded_gemma4_checkpoint_reference_two_token_continuation

echo "Gemma4 checkpoint inference smoke checks complete"
