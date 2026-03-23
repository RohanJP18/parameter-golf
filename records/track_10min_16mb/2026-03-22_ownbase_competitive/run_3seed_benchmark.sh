#!/usr/bin/env bash
# Run from repository root on a machine with CUDA + dataset (e.g. 8xH100 Runpod).
# Compares mean final val_bpb vs Parameter Golf #1 (~1.1428) — lower is better.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
SCRIPT="records/track_10min_16mb/2026-03-22_ownbase_competitive/train_gpt.py"
NPROC="${NPROC:-8}"

export DATA_PATH="${DATA_PATH:-./data/datasets/fineweb10B_sp1024/}"
export TOKENIZER_PATH="${TOKENIZER_PATH:-./data/tokenizers/fineweb_1024_bpe.model}"
export VOCAB_SIZE="${VOCAB_SIZE:-1024}"

if ! python3 -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
  echo "ERROR: CUDA required. Run this on a GPU host (e.g. 8xH100), not a CPU-only machine."
  exit 1
fi

SEEDS=(42 1337 2024)
BPBS=()
for SEED in "${SEEDS[@]}"; do
  export SEED
  export RUN_ID="ownbase_bench_${SEED}"
  echo "========== SEED=${SEED} RUN_ID=${RUN_ID} =========="
  torchrun --standalone --nproc_per_node="${NPROC}" "${SCRIPT}" 2>&1 | tee "logs_${RUN_ID}.txt"
  # Prefer exact line from tee'd log
  BPB=$(grep 'final_int8_zlib_roundtrip ' "logs_${RUN_ID}.txt" | tail -1 | sed -n 's/.*val_bpb:\([0-9.]*\).*/\1/p' || true)
  if [[ -z "${BPB}" ]]; then
    BPB=$(grep 'final_int8_zlib_roundtrip_exact ' "logs_${RUN_ID}.txt" | tail -1 | sed -n 's/.*val_bpb:\([0-9.]*\).*/\1/p' || true)
  fi
  if [[ -z "${BPB}" ]]; then
    echo "ERROR: could not parse val_bpb for seed ${SEED}"
    exit 1
  fi
  echo "SEED ${SEED} final val_bpb=${BPB}"
  BPBS+=("${BPB}")
done

# Mean (simple awk)
MEAN=$(printf '%s\n' "${BPBS[@]}" | awk '{s+=$1;n++} END{print s/n}')
echo ""
echo "=== Summary ==="
echo "Seeds: ${SEEDS[*]}"
echo "val_bpb per seed: ${BPBS[*]}"
echo "Mean val_bpb: ${MEAN}"
echo "Leaderboard #1 reference: ~1.1428 (lower is better)"
python3 -c "m=float('${MEAN}'); ref=1.1428; print('Beat #1 mean?' , m < ref, '(need margin + stats for official PR)')"
