# Stage 44 DiffEIC cross-model pilot

Protocol: `44-diffeic-cross-model-pilot-v1`

This is an exploratory, source-only preflight scaffold. It is not paper-grade
cross-model evidence. No DiffEIC weights were downloaded, no GPU experiment was
launched, and no model was loaded while preparing this scaffold.

## Frozen pilot design

- Eight fixed sources are selected by exact RGB identity from the existing
  Stage 42 manifest: `BSDS500_00.png`–`BSDS500_03.png` and
  `CLICMobile_00.png`–`CLICMobile_03.png`, four per stratum. The manifest's
  ordered 60-image list is hash-gated; the eight files are independently
  decoded as RGB PNGs and checked against their width, height, and RGB8
  fingerprint. Kodak is not a calibration source.
- One released DiffEIC rate/checkpoint is required after assets are supplied.
  The asset manifest must pin an exact DiffEIC checkout commit and the exact
  `configs/model/diffeic.yaml` SHA-256.
- Required state declarations are exact SHA-256 entries for `sd`, `lfgcm`,
  `control`, and the merged state. The first two are additionally checked
  against the hashes already pinned by `src/08_diffeic_baseline_smoke.py`;
  control and merged state must be supplied and matched to their manifest
  declarations. The merge recipe is explicit and does not run in this
  scaffold.
- Planned methods are `Native`, `UniformSQ02_control`, and
  `EntropySQ02_fixed` only when the existing SQ02 implementation is present.
  The current wrappers expose both uniform and entropy paths, but do not yet
  constitute a locked cross-model end-to-end runner. The entropy arm is fixed
  to the existing `zero_symbol_rollout` proxy and `beta_q8=160`; it has no
  Kodak calibration or learned selection.
- Future records must use complete on-disk bytes, including the SQ02 header,
  divided by valid source RGB pixels. Native has no experimental header;
  SQ02 currently has a 14-byte header (`>4sBBhhHH`). The scaffold includes a
  byte-accounting helper and does not subtract signaling bytes from bpp.
- Future decoder output must be cropped only to valid source pixels and
  converted to RGB8 before scoring. LPIPS, DISTS, PSNR, MS-SSIM, and PieAPP
  are post-selection hooks only. No learned metric is allowed to influence
  byte-only preselection; missing PieAPP is a recorded blocker, not a silent
  replacement.

## Current blocker and refusal behavior

`src/44_diffeic_cross_model_pilot.py` deliberately does not import `torch`,
DiffEIC, or a model loader. `run` always refuses after preflight and before
model load. This is required because the existing `08`, `12`, and `13`
wrappers do not jointly lock the cross-model asset merge, one released rate,
checkout/configuration, source set, full decoder path, and post-selection metric
boundary. A future runner must be added separately rather than treating a
partial wrapper call as evidence.

## Asset preparation commands

These commands only inspect or hash already supplied local files. They do not
download weights. Use an isolated asset directory outside generated outputs.

```bash
source env.sh

# 1. Confirm the existing DiffEIC checkout commit and clean state.
git -C /path/to/DiffEIC rev-parse HEAD
git -C /path/to/DiffEIC status --porcelain --untracked-files=all

# 2. Create the exact asset declaration after all four state files exist.
python3 -I src/44_diffeic_cross_model_pilot.py write-manifest \
  --repo /path/to/DiffEIC \
  --config configs/model/diffeic.yaml \
  --sd /path/to/assets/sd.ckpt \
  --lfgcm /path/to/assets/lfgcm.ckpt \
  --control /path/to/assets/control.ckpt \
  --merged-state /path/to/assets/diffeic-merged-state.pt \
  --release-id <released-model-id> \
  --release-url <released-model-url> \
  --rate <one-fixed-rate> \
  --checkpoint-id <one-fixed-checkpoint-id> \
  --out /path/to/assets/stage44-assets.json

# 3. Run source and asset preflight. The source root contains the existing
#    Stage 42 BSDS500/ and CLICMobile/ directories; no source download occurs.
python3 -I src/44_diffeic_cross_model_pilot.py preflight \
  --repo /path/to/DiffEIC \
  --stage42-sources /path/to/budget42-v1/sources.json \
  --source-root /path/to/budget42-v1 \
  --assets-manifest /path/to/assets/stage44-assets.json \
  --report /path/to/stage44-preflight.json
```

If any source, commit, config, state hash, or required wrapper gate fails, the
command exits nonzero with each blocker and does not load a model. Calling
`run` is currently expected to exit nonzero even after a successful preflight;
that refusal is intentional until the safe end-to-end runner is implemented.
