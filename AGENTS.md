# Repository Guidelines

For the current OneDC research scope, evidence audit and experiment handoff, start with [research/README.md](research/README.md) and the experiment constraints in [CLAUDE.md](CLAUDE.md).

## Project Structure & Module Organization

This repository is a Python proof of concept for entropy-guided spatially varying diffusion compression. The numbered scripts in `src/` cover Kodak dataset setup, CompressAI hyperprior diagnostics, spatial noise schedule comparisons, and latent denoiser training and evaluation. Kodak PNGs live in `data/kodak/`. Experiments write plots to `outputs/figures/` and JSON metrics to `outputs/results/`.

## Build, Test, and Development Commands

From the repository root, start Bash and run `source env.sh` to configure local paths and caches. For a fresh setup, run `python3 -m venv .venv` and `python -m pip install -r requirements.txt` after sourcing the environment. Run the relevant stages with these commands.

| Command | Purpose |
| --- | --- |
| `python src/01_download_kodak.py` | Fetches the 24 Kodak images needed by the experiments. |
| `python src/02_hyperprior_diag.py` | Evaluates codec baselines and generates hyperprior heatmaps. |
| `python src/03_oracle_spatial_noise.py` | Compares analytical schedules and MSE and LPIPS oracle results. |
| `python src/04_sv_diffusion_poc.py` | Trains a spatially varying denoiser and evaluates held-out images. |

Keep generated datasets, results, runtimes, and caches out of Git. Run `./cleanup.sh status` to check local disk usage.

## Coding Style & Naming Conventions

Use four spaces for Python indentation, `snake_case` for functions and variables, `PascalCase` for classes, and `UPPER_SNAKE_CASE` for constants. Follow the `NN_descriptive_name.py` pattern for new experiment stages and use repository-relative paths derived from `Path(__file__)`. The repository has no configured formatter or linter.

## Testing Guidelines

The repository has no automated test suite or coverage threshold. Run `python -m compileall -q src` for Python syntax checks and `bash -n env.sh && bash -n cleanup.sh` for shell syntax checks. Run the affected experiment on Kodak and inspect the resulting JSON and plots. When changing the denoiser, verify that the four held-out images remain outside its training split.

## Commit & Pull Request Guidelines

The repository has no commit history yet. Use short, imperative commit subjects. In pull requests, describe the experiment or behavior changed, list the verification commands and device used, and link related issues when applicable. Include representative plots or before-and-after metrics for changes to experiment results.
