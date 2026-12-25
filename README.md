# Entropy-Guided Spatially Varying Diffusion Compression — Isolated PoC

All Python runtimes, packages, caches (`uv`, `pip`, `torch`, `matplotlib`), datasets, and outputs live strictly inside this directory. **Zero global pollution.**

## Research status

Start with the [research index](research/README.md), [evidence ledger](research/evidence.md) and [experiment handoff](research/handoff.md). [Stage 42b](Stage42b.md) replays existing OneDC candidates without measuring runtime. The [eight-image DiffEIC pilot](Stage44.md) found mixed metric directions; the [30-image replication](research/handoff.md#stage-44b) has verified inputs, not results.

[Stage 45](Stage45.md) retests global and spatial search on the same 60 Stage 42 sources using a shared FP32 step path and equal operation counts. With the finer Q14 grid, spatial search reduced the three-rate mean objective on 55/60 sources (paired ΔJ −0.002763, 95% CI [−0.003347, −0.002196]). The [source snapshot](src/stage45/) requires the frozen experiment environment and archives; see the [handoff](research/handoff.md#stage-45).

[Stage 46](Stage46.md) tests whether the 14 global candidates were too concentrated near the byte target. Broader Q14 scale coverage improved global search, but the original spatial search still achieved lower mean J on 53/60 sources (paired ΔJ −0.002046, 95% CI [−0.002692, −0.001428]). The [source snapshot](src/stage46/) and [audit instructions](research/handoff.md#stage-46) distinguish the 171 retained records from the nine measured under a separate recovery lock.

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
