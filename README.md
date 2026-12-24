# Entropy-Guided Spatially Varying Diffusion Compression — Isolated PoC

All Python runtimes, packages, caches (`uv`, `pip`, `torch`, `matplotlib`), datasets, and outputs live strictly inside this directory. **Zero global pollution.**

## Research status

Start with the [research index](research/README.md), [evidence ledger](research/evidence.md) and [experiment handoff](research/handoff.md). [Stage 42b](Stage42b.md) replays existing OneDC candidates without measuring runtime. The [eight-image DiffEIC pilot](Stage44.md) found mixed metric directions; the [30-image replication](research/handoff.md#stage-44b) has verified inputs, not results.

## Quick Usage
```bash
source env.sh
python src/01_download_kodak.py        # Download Kodak 24 lossless PNGs (~18 MB)
python src/02_hyperprior_diag.py       # CompressAI baselines + Hyperprior spatial stats & heatmaps
python src/03_oracle_spatial_noise.py  # Analytical schedules + Per-image MSE vs LPIPS Oracle diagnostic
python src/04_sv_diffusion_poc.py      # Multi-step Spatially-Varying Latent Diffusion PoC
```

## One-Click Clean Removal
```bash
./cleanup.sh status   # Check disk usage
./cleanup.sh cache    # Clear build/download caches
./cleanup.sh env      # Delete Python runtime, venv, caches & datasets (keeps src/ and outputs/)
./cleanup.sh all      # Delete everything generated (keeps only src/)
```
Deleting this entire folder (`rm -rf /Users/123kaze/Project/Diffsion`) leaves **0 bytes** behind on macOS.
