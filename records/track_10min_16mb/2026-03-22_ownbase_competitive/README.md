# Own-base competitive stack (Parameter Golf)

This record is an **evolution of the repository root** [`train_gpt.py`](../../../train_gpt.py): the same structure (Muon, GQA, U-Net skips, tokenizer-agnostic bpb) was extended here with techniques documented on the public leaderboard, **re-implemented in this file** rather than by copying another submission’s script.

**RunPod:** see repo root [`RUNPOD.md`](../../../RUNPOD.md) — Jupyter Lab → Terminal → `bash records/track_10min_16mb/2026-03-22_ownbase_competitive/quickstart_on_pod.sh` after cloning **your** branch that contains this folder.

## Run (8×H100, from repo root)

```bash
pip install -r records/track_10min_16mb/2026-03-22_ownbase_competitive/requirements.txt
# data + tokenizer per main README
RUN_ID=ownbase_v1 \
DATA_PATH=./data/datasets/fineweb10B_sp1024/ \
TOKENIZER_PATH=./data/tokenizers/fineweb_1024_bpe.model \
VOCAB_SIZE=1024 \
torchrun --standalone --nproc_per_node=8 \
  records/track_10min_16mb/2026-03-22_ownbase_competitive/train_gpt.py
```

## What this adds vs root baseline

| Piece | Notes |
|--------|--------|
| Train | seq 2048, 786432 tokens/step, warmdown 3000 (wall-clock aware), Muon WD 0.04, AdamW WD 0.04 on embed/scalars, grad clip 0.3, Muon momentum warmup 0.92→0.99 |
| Model | 10 layers, 3× MLP, **SmearGate**, **BigramHash(10240, dim 128)**, orthogonal init + muP-style output scale |
| SWA | From last 40% of warmdown (`swa_start_frac=0.4`), every 50 steps |
| Export | **int5** MLP weights, **int6** attn + bigram matrices, **fp16** `tok_emb` + last block `c_k`; **zstd-22**; **3%** magnitude prune on large 2D weights before quant |
| QAT | **STE** per-row fake quant on `CastedLinear` during training (clip 15 = MLP, 31 = attn + bigram proj), aligned with export. Disable with `QAT_DURING_TRAIN=0`. |
| Eval | **Sliding window** stride 64 (submission `val_bpb` is post–roundtrip-quant on this eval) |

Optional: `bash records/track_10min_16mb/2026-03-22_ownbase_competitive/eval/eval.sh` (expects repo root layout; sets `NPROC=8` by default).

**Automated 3-seed check vs #1:** from repo root on a CUDA machine with data installed:

`bash records/track_10min_16mb/2026-03-22_ownbase_competitive/run_3seed_benchmark.sh`

It runs seeds 42 / 1337 / 2024, parses `final_int8_zlib_roundtrip` `val_bpb`, and prints the mean (cannot run on CPU-only laptops).

## Before opening a leaderboard PR

1. Run **≥3 seeds** on 8×H100 SXM; fill `submission.json` with mean `val_bpb`, artifact bytes, author fields.
2. Confirm **train + eval each &lt; 600s** and **code + compressed weights &lt; 16,000,000** bytes.
3. Show **p &lt; 0.01** vs current SOTA per challenge rules.

## Planned follow-ups

- Further bigram / prune / SWA sweeps; optional staged QAT (only in warmdown) if full-run STE needs tuning.
