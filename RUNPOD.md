# RunPod quick path (recommended)

You develop on your Mac; **training runs on the GPU pod**.

## 1. Start a pod

Pick a **cheap GPU** first (e.g. **A40** or **RTX 4090**) to verify everything. Add credits, deploy, wait until **Running**.

## 2. Get a shell (easiest)

1. Open **Connect** → **Jupyter Lab** (port 8888).
2. **File → New → Terminal** (or Launcher → Terminal).

(Alternatively: turn on **Web terminal**, or add your **SSH public key** and `ssh` in.)

## 3. One-shot setup + smoke train

**If this repo (with `records/track_10min_16mb/2026-03-22_ownbase_competitive/`) is on GitHub**, clone **your fork** (or push your branch first), then:

```bash
cd /workspace
git clone https://github.com/<YOU>/parameter-golf.git
cd parameter-golf
bash records/track_10min_16mb/2026-03-22_ownbase_competitive/quickstart_on_pod.sh
```

The script installs deps, downloads FineWeb `sp1024` data if missing, and runs training with `nproc` = number of visible GPUs (1 on a 1×GPU pod).

**Use upstream OpenAI clone without this record?** Clone `openai/parameter-golf` and follow the [main README](README.md) `train_gpt.py` path instead, or merge your branch that contains this record.

### Environment overrides

| Variable | Meaning |
|----------|---------|
| `REPO_URL` | Git clone URL (default: `https://github.com/openai/parameter-golf.git`) |
| `REPO_DIR` | Where to clone (default: `/workspace/parameter-golf`) |
| `NPROC` | Override GPU count for `torchrun` (default: `torch.cuda.device_count()`) |

## 4. Read the score

In the log, find **`final_int8_zlib_roundtrip`** and **`val_bpb`**. Lower is better vs leaderboard ~1.1428.

## 5. Leaderboard-class run

For **8×H100** / **10 minute** official settings, use an **8×H100** pod and:

```bash
NPROC=8 bash records/track_10min_16mb/2026-03-22_ownbase_competitive/quickstart_on_pod.sh
```

(or `run_3seed_benchmark.sh` after a full data download).
