#!/usr/bin/env bash
# Best default path on RunPod: open Jupyter Lab → New → Terminal, then:
#   curl -sSL ... | bash
# or: bash quickstart_on_pod.sh
#
# Clones repo (if needed), installs deps, downloads FineWeb sp1024, runs 1-GPU smoke training.
set -euo pipefail

WORK="${WORKSPACE:-/workspace}"
REPO_URL="${REPO_URL:-https://github.com/openai/parameter-golf.git}"
REPO_DIR="${REPO_DIR:-$WORK/parameter-golf}"

if [[ ! -d "$REPO_DIR/.git" ]]; then
  echo "Cloning $REPO_URL -> $REPO_DIR"
  git clone "$REPO_URL" "$REPO_DIR"
fi
cd "$REPO_DIR"
git pull --ff-only 2>/dev/null || true

RECORD="records/track_10min_16mb/2026-03-22_ownbase_competitive/train_gpt.py"
if [[ ! -f "$RECORD" ]]; then
  echo "ERROR: $RECORD not found."
  echo "Clone a repo/branch that contains this submission (your fork), e.g.:"
  echo "  REPO_URL=https://github.com/<YOU>/parameter-golf.git $0"
  exit 1
fi

echo "Installing Python dependencies..."
python3 -m pip install -q --upgrade pip
python3 -m pip install -q -r requirements.txt
python3 -m pip install -q -r records/track_10min_16mb/2026-03-22_ownbase_competitive/requirements.txt

if [[ ! -d "$REPO_DIR/data/datasets/fineweb10B_sp1024" ]] || [[ -z "$(ls -A "$REPO_DIR/data/datasets/fineweb10B_sp1024" 2>/dev/null || true)" ]]; then
  echo "Downloading FineWeb (sp1024 challenge export) — may take a while..."
  python3 data/cached_challenge_fineweb.py --variant sp1024
else
  echo "Data directory already present; skip download."
fi

export DATA_PATH="${DATA_PATH:-./data/datasets/fineweb10B_sp1024/}"
export TOKENIZER_PATH="${TOKENIZER_PATH:-./data/tokenizers/fineweb_1024_bpe.model}"
export VOCAB_SIZE="${VOCAB_SIZE:-1024}"
export RUN_ID="${RUN_ID:-smoke_$(date +%s)}"
export SEED="${SEED:-42}"

NPROC="${NPROC:-$(python3 -c 'import torch; print(torch.cuda.device_count() or 1)')}"
echo "Starting training: RUN_ID=$RUN_ID SEED=$SEED nproc=$NPROC"
exec torchrun --standalone --nproc_per_node="$NPROC" \
  records/track_10min_16mb/2026-03-22_ownbase_competitive/train_gpt.py
