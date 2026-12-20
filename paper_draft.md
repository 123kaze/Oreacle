# Low-Signaling Spatial Quantization Search for Frozen Generative Image Compression

> **Draft status.** This manuscript draft is based on the completed and pushed OneDC evidence through Stage 43. Cross-architecture validation is not included as completed evidence. All numerical claims below are restricted to the locked protocols, source sets, methods, and metrics described in the corresponding stage reports.

## Abstract

Generative image codecs can produce multiple reconstructions at similar rates, but it is unclear how the geometry of a test-time search space affects the quality of per-image rate-distortion selection. We study this question without retraining a released generative image codec. We introduce a low-signaling spatial quantization search for frozen OneDC, in which a shared decoder applies one of a fixed bank of spatial quantization actions together with a Q8 scale transmitted in an experimental three-byte action header. The encoder searches real bitstreams and selects a reconstruction using the complete-stream objective $J=\mathrm{LPIPS}+\mathrm{DISTS}+\lambda\,\mathrm{bpp}$.

Our central experiment matches the search operation budget of a global-scale baseline: each method uses 210 unique probe encodes, 14 replay encodes, and 14 candidate decodes and metric evaluations per image and rate. On 60 fingerprint-screened full-resolution images from BSDS500 and CLIC Mobile Validation 2020 at three official OneDC operating points, the pre-specified spatial seed `R14_BM_231` improves the three-rate source-level objective relative to `Global14_BM` by $\Delta J=-0.004267$ with a 95% paired source bootstrap interval of $[-0.004942,-0.003583]$. The corresponding three-point macro-average BD-rate is -1.71% for LPIPS and -11.36% for DISTS using PCHIP integration (−1.73% and −10.50% with log-linear interpolation). Spatial search also produces substantially more distinct RGB8 reconstructions inside the byte-feasible band while taking similar measured search time to the global baseline.

A post-selection audit with the independent PieAPP full-reference metric gives a smaller and uncertain transfer: the main seed has $\Delta\mathrm{PieAPP}=-0.000542$ relative to the global baseline, with a 95% interval $[-0.012168,+0.010807]$ and macro BD-rate of -1.02%/−0.38% (PCHIP/log-linear). Thus, the evidence supports stable improvement of the pre-defined LPIPS+DISTS objective and weak directional consistency on an unused perceptual metric, but does not establish a statistically decisive human-perception gain or cross-architecture generalization. The method is intended for offline or test-time rate-distortion optimization; its search cost is much higher than native OneDC encoding.

## 1. Introduction

Generative image compression changes the usual rate-distortion trade-off. A decoder is not restricted to a single reconstruction at a given approximate rate: changing quantization behavior can alter the decoded image while preserving a similar entropy-coded stream size. This creates an opportunity for per-image search, especially when the codec is already trained and the deployment objective is perceptual rate-distortion rather than real-time encoding.

However, the search space itself may determine whether this opportunity is useful. A global quantization scale changes all spatial locations in the same way. A spatially varying action changes the quantization field across the latent representation and can therefore generate a different set of reconstructions at similar byte counts. It is not obvious whether the apparent advantage of a spatial method comes from its larger search budget, from its signaling overhead, or from the geometry of the reachable reconstruction set.

This paper studies that question in a controlled setting. We freeze the released OneDC generative image codec and perform no additional model training. We compare a low-signaling spatial quantization bank against a global-scale search under the same number of unique probe encodes, replay encodes, and candidate decodes. Every candidate is evaluated as a complete real bitstream, including the experimental action header, and the final winner is independently decoded and checked.

The main result is that spatial search remains advantageous under the matched operation budget. On a new 60-image source set and three operating points, a pre-specified spatial seed improves the locked LPIPS+DISTS rate-distortion objective with a paired source-level interval below zero. The spatial search also produces many more distinct RGB8 reconstructions within the allowed byte band, providing a plausible mechanism for the improved per-image selection outcome.

The independent perceptual audit is deliberately reported with a restrained interpretation. PieAPP, which was not used to select candidates, shows a weak directionally favorable result for the main spatial seed, but its source bootstrap interval crosses zero. We therefore do not claim that the method universally improves human perceptual quality. Instead, we characterize a specific and reproducible phenomenon in frozen OneDC: search geometry affects the diversity and quality of byte-feasible reconstructions available to test-time rate-distortion selection.

### Contributions

1. **A low-signaling spatial search protocol for frozen generative compression.** We define a shared-bank spatial quantization action with explicit byte accounting and a decoder-compatible experimental three-byte header.
2. **A matched-budget real-bitstream comparison.** We compare spatial and global search using exactly 210 unique probe encodes, 14 replay encodes, and 14 candidate decodes and metric evaluations per image and operating point.
3. **A controlled empirical analysis of search geometry.** Across new sources, three official operating points, and four fixed spatial seeds, spatial search produces more distinct byte-feasible RGB8 reconstructions and improves the pre-defined LPIPS+DISTS objective relative to the matched global baseline.
4. **An independent perceptual audit and explicit limits.** PieAPP is evaluated only after candidate selection and is reported as weak directional evidence with a cross-zero interval. We also report the large offline search cost and restrict the claims to frozen OneDC and the locked protocol.

## 2. Related Work

This section should be completed with verified references before submission. The related-work discussion should cover four areas:

1. learned image compression and entropy-model-based rate-distortion optimization;
2. generative image compression and diffusion-based image codecs;
3. spatially adaptive quantization, latent modulation, and content-adaptive entropy coding;
4. test-time optimization, candidate search, and perceptual rate-distortion selection.

The paper should avoid unverified priority claims such as “the first” or “the only” method. The contribution is best positioned as a controlled study and method for low-signaling search in a frozen generative codec, rather than as a universal replacement for learned compression or as a new end-to-end trained codec.

## 3. Problem Formulation

Let $x$ be an RGB source image and let a frozen generative codec encode a latent representation into a complete stream. For a candidate action $a$ and Q8 scale $q$, let

\[
  s(x;a,q)=\mathrm{Encode}(x;a,q)
\]

be the complete stream, including all codec bytes and the experimental action header. The decoder reconstructs

\[
  \hat{x}(a,q)=\mathrm{Decode}(s(x;a,q)).
\]

We use the locked objective

\[
  J(x;a,q)=\mathrm{LPIPS}(x,\hat{x})+\mathrm{DISTS}(x,\hat{x})
          +\lambda\,\mathrm{bpp}(s),
\]

where bpp is computed from the actual complete stream size and the valid source pixel count. Lower is better. Candidate selection is restricted to streams whose complete byte count is within ±8 bytes of the Native OneDC target for the same source and operating point.

The spatial action bank is shared between the encoder and the modified decoder. The experimental header contains a signed int16 Q8 scale and an uint8 action or slot index, for a total of three signaling bytes. This header is included in the complete stream byte count and bpp. The resulting stream is not a stock OneDC bitstream that can be decoded by an unmodified released decoder.

## 4. Low-Signaling Spatial Search

### 4.1 Frozen codec and action bank

We use the released OneDC model at its official operating points $\lambda\in\{1.8,2.9,4.6\}$. Model weights, VAE/configuration files, shared helpers, source manifests, and candidate templates are frozen by the run lock. No gradients or parameter updates are used during search.

The spatial bank contains the uniform action at slot 0 and 13 fixed spatial templates at slots 3 through 15. Four deterministic random seeds are evaluated: 231, 1231, 2231, and 3231. The bank is generated before the confirmation run and is not selected based on the Stage 42 outcomes.

The global baseline uses only the uniform action and searches its Q8 scale. Both methods use the same Q8 domain $[-256,256]$, the same byte matching tolerance, and the same candidate selection rule.

### 4.2 Matched operation budget

For every non-Native method, source, and operating point:

- 210 unique probe encodes;
- 14 replay encodes;
- 14 candidate decodes and metric evaluations;
- one additional independent decode of the saved winner for final audit, excluded from search time.

The 14 candidates are selected from the probe streams by closest complete byte count to the Native target. The final winner is the minimum-$J$ feasible decoded candidate, with deterministic tie-breaking by objective, byte error, action index, and scale.

Equal operation counts are not assumed to imply equal wall-clock time. Spatial and global actions may have different per-encode costs, so measured search time and decoded-output diversity are reported separately.

### 4.3 Search procedure

```text
Input: source x, frozen OneDC model, Native target byte count B,
       action set A, Q8 domain Q, byte tolerance 8

1. Probe 210 unique (action, scale) pairs using the locked adaptive locate
   and deterministic center-out fill schedule.
2. Sort probes by (abs(bytes - B), action index, abs(scale), scale).
3. Replay and decode the 14 nearest probes.
4. Keep candidates with abs(bytes - B) <= 8.
5. Select the candidate with minimum
      LPIPS(x, x_hat) + DISTS(x, x_hat) + lambda * bpp.
6. Save the complete stream and independently decode it again.
7. Verify the independent RGB8 reconstruction is bit-exact with the winner.
```

## 5. Experimental Protocol

### 5.1 Evidence stages

The study is organized into distinct evidence stages:

- **Stage 38:** initial frozen OneDC benchmark on 95 images and three operating points, producing 285 image-rate records and the original RD evidence.
- **Stage 39:** read-only post-hoc analysis of Stage 38 candidate records. It does not constitute new codec evidence or independent timing evidence.
- **Stage 41:** real-stream confirmation on 60 additional fingerprint-screened sources, with four fixed spatial seeds. Its global and spatial search budgets were not equal, so it is supportive but not the matched-budget test.
- **Stage 42:** formal matched-budget confirmation on another 60-source set. This is the primary causal comparison between the locked spatial and global search schedules.
- **Stage 43:** post-selection independent PieAPP evaluation of all Stage 42 final winners. It does not rerun candidate search or add new source selection.

### 5.2 Sources and independence

Stage 42 uses 30 BSDS500 test images and 30 CLIC Mobile Validation 2020 images at native resolution. The selected RGB identities have no exact overlap with the Stage 41 source set and were screened against the recorded historical identity set. This supports independence from the recorded experimental history, but does not prove that the images were absent from the full pretraining data of the released OneDC model.

The three operating points for the same source are repeated measurements, not independent images. Source-level summaries first average the three rates per image and then assign equal weight to the BSDS500 and CLIC Mobile strata.

### 5.3 Statistics and RD curves

The primary interval uses paired source resampling within each stratum. Each of the two strata contributes 30 source values, and 10,000 bootstrap draws are generated with `random.Random(42000)` for Stage 42. Stage 43 uses the pre-registered seed 43000. The reported endpoints are the sorted bootstrap values at indices 250 and 9750.

Three-point BD-rate is computed from the three stratum mean operating points. Integration is restricted to the common distortion support and does not extrapolate. Both PCHIP and log-linear interpolation are reported. BD-rate values are point estimates and should not be read as confidence intervals for the source-level $J$ comparison.

## 6. Results

### 6.1 Main matched-budget result

The pre-specified main comparison is `R14_BM_231` minus `Global14_BM`. Negative $\Delta J$ favors spatial search.

| Spatial seed | Three-rate mean $\Delta J$ | 95% paired source interval | BSDS500 mean $\Delta J$ | CLIC Mobile mean $\Delta J$ |
|---|---:|---:|---:|---:|
| **231 (primary)** | **−0.004267** | **[−0.004942, −0.003583]** | −0.007207 | −0.001328 |
| 1231 | −0.004203 | [−0.004749, −0.003653] | −0.006712 | −0.001694 |
| 2231 | −0.004379 | [−0.005003, −0.003745] | −0.007157 | −0.001602 |
| 3231 | −0.004680 | [−0.005328, −0.004017] | −0.007696 | −0.001663 |

For the primary seed, all 30 BSDS500 source means and all 30 CLIC Mobile source means are negative. The source-level three-rate average is the pre-defined primary statistic; it does not imply that every individual image-rate pair improves.

### 6.2 Three-point BD-rate

The following macro-average values equally weight the two source strata. Each entry is PCHIP / log-linear interpolation in percent.

| Method | Reference | LPIPS BD-rate | DISTS BD-rate |
|---|---|---:|---:|
| Global14_BM | Native | −0.35 / −0.51 | −1.68 / −1.91 |
| R14_BM_231 | Native | −2.01 / −2.19 | −12.52 / −11.90 |
| **R14_BM_231** | **Global14_BM** | **−1.71 / −1.73** | **−11.36 / −10.50** |
| R14_BM_1231 | Global14_BM | −1.48 / −1.45 | −11.70 / −11.14 |
| R14_BM_2231 | Global14_BM | −1.75 / −1.78 | −11.40 / −10.83 |
| R14_BM_3231 | Global14_BM | −2.00 / −1.91 | −12.02 / −11.52 |

The DISTS improvement is larger than the LPIPS improvement. Both metrics participate in the Stage 42 selection objective, so this table alone cannot establish transfer to human preference.

### 6.3 Candidate diversity and search cost

The diversity measure counts distinct decoded RGB8 images among candidates that satisfy the ±8-byte feasibility band. At $\lambda=2.9$ on BSDS500, the primary spatial seed produces 13.50 distinct feasible RGB8 reconstructions per image on average, compared with 2.33 for the global baseline. The corresponding search times are 4.63 and 4.64 seconds per image.

| $\lambda$ | Stratum | Spatial distinct feasible RGB8 | Global distinct feasible RGB8 | Spatial search seconds | Global search seconds |
|---:|---|---:|---:|---:|---:|
| 1.8 | BSDS500 | 13.47 | 1.70 | 4.84 | 4.83 |
| 1.8 | CLIC Mobile | 6.43 | 1.00 | 24.89 | 24.93 |
| 2.9 | BSDS500 | 13.50 | 2.33 | 4.63 | 4.64 |
| 2.9 | CLIC Mobile | 6.97 | 1.00 | 24.64 | 24.72 |
| 4.6 | BSDS500 | 13.33 | 3.27 | 4.70 | 4.76 |
| 4.6 | CLIC Mobile | 9.87 | 1.07 | 24.51 | 24.57 |

The observation is consistent with a candidate-diversity explanation: spatial actions expose more distinct feasible reconstructions to the same candidate-selection stage. The experiment does not isolate diversity as the only causal factor.

The measured search cost is much larger than native encoding. Averaged over the three rates, primary spatial and global search take about 4.768 and 4.788 seconds per BSDS500 image, respectively, compared with 0.045 seconds for Native. On CLIC Mobile, the corresponding values are about 25.124 and 25.187 seconds, compared with 0.445 seconds for Native. The method should therefore be presented as an offline or test-time optimization method rather than a real-time codec.

### 6.4 Independent PieAPP audit

PieAPP is evaluated after candidate selection and is not part of the Stage 42 objective. The audit covers all 1,080 final reconstructions from Stage 42 using the locked full-reference PieAPP model and full-resolution RGB8 inputs.

For the primary seed relative to `Global14_BM`:

- three-rate source mean: $\Delta\mathrm{PieAPP}=-0.000542$;
- 95% paired source interval: $[-0.012168,+0.010807]$;
- macro PieAPP BD-rate: −1.02% / −0.38% (PCHIP / log-linear);
- BSDS500 source mean: −0.001810;
- CLIC Mobile source mean: +0.000726.

The interval crosses zero. All four spatial seeds have negative three-rate mean PieAPP differences relative to Global14, but their source bootstrap intervals also cross zero. The correct interpretation is weak directional consistency, not a statistically decisive independent perceptual advantage.

This audit partially addresses the concern that the method may only optimize LPIPS and DISTS. It does not constitute a new human-subject experiment: PieAPP is trained from human pairwise preferences, but no observers were recruited in this study. The paper should not claim a proven improvement in human subjective quality.

## 7. Discussion

The results support a narrow conclusion. Under a frozen OneDC model, fixed three-byte experimental signaling, and the matched operation budget, spatial quantization search improves the pre-defined LPIPS+DISTS rate-distortion objective over the tested global-scale search. The spatial action bank creates substantially more distinct feasible RGB8 reconstructions, which is a plausible explanation for the gain in per-image selection.

The evidence does not support several broader claims:

- it does not show that every spatial action bank is better than every global search;
- it does not show that the mechanism transfers to another compression architecture;
- it does not show that the method improves human preference with statistical certainty;
- it does not make the method real-time or low-complexity relative to native OneDC encoding;
- it does not turn the experimental three-byte header into a stock OneDC bitstream.

The Stage 43 result is important precisely because it keeps the claim calibrated. The target objective improves robustly, while an unused perceptual metric gives a smaller cross-zero result. This is compatible with partial metric transfer and possible metric-specific selection effects.

## 8. Limitations and Future Work

1. **Architecture scope.** The completed evidence is specific to OneDC. Cross-architecture validation is future work. A DiffEIC pilot is not yet executable in the current environment because the required verified checkpoints are absent.
2. **Offline cost.** Spatial and global search are roughly 56–106 times slower than native encoding in the tested measurements. Search acceleration, caching, or learned proposal mechanisms are needed for practical deployment.
3. **Experimental signaling.** The three-byte action header assumes a shared candidate bank and modified decoder. It is a research protocol, not a drop-in stock codec bitstream.
4. **Perceptual evaluation.** PieAPP provides weak directional evidence with a cross-zero interval. A human study with pre-registered randomization and blind pairwise comparison would be stronger evidence, but is outside the completed study.
5. **Source and model history.** RGB fingerprint screening establishes independence from recorded experimental identities and Stage 41 sources, not independence from all possible training data of the released model.
6. **Rate support.** BD-rate uses only three operating points and is reported with interpolation sensitivity. More operating points would reduce curve sensitivity.

## 9. Reproducibility and Artifact Availability

The checked-in repository contains the frozen Stage 41–43 runners, source-selection helpers, protocols, and offline auditors. The Stage 38 public audit bundle contains path-redacted records, RD tables, and a standalone numerical recomputation script. The full Stage 41–43 source images, model weights, and binary bitstreams remain in the experiment environments and are not committed to Git.

The key offline audit commands are:

```bash
# Stage 38 numerical audit
python3 -I outputs/results/stage38-audit-9dfa86d8/recompute.py

# Stage 42 record, budget, bootstrap, and BD-rate audit
python3 -I src/42_onedc_results.py <stage42-archive>

# Stage 43 PieAPP record and summary audit
.local_env/cpu37/bin/python -I src/43_onedc_independent_perceptual.py \
    report --parent <stage42-archive> --run <stage43-archive> \
    --integrator src/38_onedc_protocol.py
```

The final manuscript should include the exact code commit, lock identifiers, checkpoint hashes, source-manifest hashes, metric version, and the distinction between checked-in protocol code and private/generated experiment payloads.

## 10. Conclusion

We presented a low-signaling spatial quantization search for a frozen generative image codec and evaluated it through a staged real-bitstream protocol. The key controlled result is that spatial search outperforms a matched global-scale search on the locked LPIPS+DISTS rate-distortion objective while exposing more distinct byte-feasible RGB8 reconstructions. The improvement is reproducible across fixed spatial seeds and new source strata under the tested OneDC protocol.

An independent PieAPP audit shows weak directional consistency but a cross-zero interval, so the evidence should be stated as objective-specific rate-distortion improvement with uncertain transfer to an unused perceptual metric. The method is computationally expensive and architecture-specific. These limits define the appropriate contribution: an empirical study showing that search geometry matters for offline rate-distortion optimization in frozen generative image compression.

## Appendix A. Locked Numerical Summary

| Quantity | Value |
|---|---:|
| Stage 42 sources | 60 (30 BSDS500 + 30 CLIC Mobile) |
| Stage 42 image-rate records | 180 |
| Stage 42 rates | 1.8, 2.9, 4.6 |
| Stage 42 primary source mean $\Delta J$ | −0.004267 |
| Stage 42 primary 95% interval | [−0.004942, −0.003583] |
| Stage 42 primary LPIPS BD-rate | −1.71% / −1.73% |
| Stage 42 primary DISTS BD-rate | −11.36% / −10.50% |
| Stage 43 PieAPP scores | 1,080 |
| Stage 43 primary $\Delta$PieAPP | −0.000542 |
| Stage 43 primary 95% interval | [−0.012168, +0.010807] |
| Stage 43 primary PieAPP BD-rate | −1.02% / −0.38% |
| Stage 42 non-Native probe budget | 210 unique encodes |
| Stage 42 replay budget | 14 encodes |
| Stage 42 candidate budget | 14 decodes and scores |
| Experimental signaling | 3 bytes per search stream |

## Appendix B. Claim Calibration

| Claim | Supported wording | Avoid |
|---|---|---|
| Main efficiency result | “improves the locked LPIPS+DISTS rate-distortion objective under matched OneDC search budgets” | “universally improves perceptual quality” |
| Mechanism | “produces more distinct byte-feasible reconstructions, consistent with a diversity explanation” | “proves diversity is the causal mechanism” |
| Independent metric | “PieAPP shows weak directional consistency with a cross-zero interval” | “independent perceptual superiority is statistically established” |
| Scope | “frozen OneDC and the tested action/search protocol” | “generalizes to all generative codecs” |
| Complexity | “offline/test-time optimization” | “practical real-time compression” |
| Signaling | “experimental three-byte action header with a matching decoder” | “stock OneDC bitstream” |
