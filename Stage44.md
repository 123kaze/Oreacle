# Stage 44：DiffEIC 跨架构小规模 pilot

主协议：`44-diffeic-sq02-v2`；后选择评分：`44-diffeic-postselect-v1`。

## 结果摘要

这是单一已发布 DiffEIC `1_2_4` checkpoint、8 张图、单一固定配置的探索性 pilot，不是正式跨架构确认。结果显示 SQ02 能用真实完整码流和修改后解码器运行，但固定熵空间量化没有给出一致的感知改善方向。

| 子集 | n | ΔLPIPS（E−U） | ΔDISTS（E−U） | ΔPieAPP（E−U） | ΔPSNR dB（E−U） | ΔMS-SSIM（E−U） |
|---|---:|---:|---:|---:|---:|---:|
| 全部 pilot | 8 | +0.001600 | −0.001177 | −0.012949 | −0.1699 | −0.004954 |
| ±8 B 匹配子集 | 6 | +0.001143 | −0.001547 | −0.040565 | −0.1363 | −0.005335 |
| BSDS 匹配 | 4 | +0.000720 | −0.001687 | −0.082087 | −0.1092 | −0.006089 |
| CLIC 匹配 | 2 | +0.001988 | −0.001266 | +0.042478 | −0.1905 | −0.003828 |

E=`EntropySQ02_fixed`，U=`UniformSQ02_control`。LPIPS/DISTS/PieAPP 越低越好，PSNR/MS-SSIM 越高越好。匹配子集中的 DISTS/PieAPP 均值向好，但 LPIPS、PSNR、MS-SSIM 均值向坏；分数据集也不一致。这里是 n=6 的描述性均值，没有预注册推断检验或置信区间，不能称为统计显著或稳健的跨架构感知收益。

- 8 张来自 Stage 42 固定源图：BSDS500 4 张、CLICMobile 4 张，按精确 RGB 身份核对；未用 Kodak 校准。
- 熵 SQ02 相对 uniform SQ02 的完整文件字节差依次为 `0, 0, 0, −4, +16, −8, +8, +12` B。只有 6/8 在预定 ±8 B 带内：4 BSDS + 2 CLIC。未匹配的两张保留并评分，但不纳入 matched-6 汇总。
- SQ02 的 14-byte 实验头完整计入 bpp。Native 无实验头。Uniform SQ02 的正文与 Native 正文逐字节一致，8/8 图在相同图像 seed 下 Native/Uniform RGB8 与全部指标完全相同。
- 三臂的 24 条完整码流都经过实际解码和 RGB8 写盘校验。两条 SQ02 路径额外逐项核对符号和 CDF 索引。这里只报告单速率的字节与图像指标，不报告 BD-rate 或 OneDC 的 `J`。
- 熵分配固定为 `zero_symbol_rollout`、`beta_q8=160`。以 `scale_q8=0` 的 Uniform 完整文件为目标，调用 Stage 13 的 `match_bytes`，不以感知指标选候选。`bpp = 8 × 完整文件字节数 / (原图宽 × 原图高)`，不把补边计入分母。

## 冻结和运行审计

- 代码、模型、配置、输入及运行时锁见 `outputs/results/stage44-diffeic-pilot-20261220/pilot03/locked.json`；pilot 完成清单和逐图记录分别为 `complete.json` 和 `<stem>/record.json`。后选择指标在 `postselect.json`，通过完成清单哈希链接。
- DiffEIC 上游 commit `9c21915746d37b144f980bb35e144ec9c0977de9`，源码树 SHA-256 `aaeb8e83b959adf57891cf2d41e9bf0aa6c30d36a0466410c21e332d9303d0b8`，配置 SHA-256 `4383a38bbf94eeba92cb69c1784cea20bb11de95b11e76d6d7b87fcd60bae2cd`。使用 DiffEIC 发布 1_2_4；原始 SD、LC 和 merged-state 摘要分别锁在 JSON 中。按 `08_diffeic_baseline_smoke.py` 受限合并并对 2,154 个张量逐个 bitwise 对照 merged state。
- 环境为 RTX 4090 D / CUDA 12.4 / PyTorch 2.5.1+cu124；50 步 DDPM、float32、TF32、固定逐图 seed、完整原分辨率，右/下 pad 到 64 后只裁回有效原图区域。
- Native 首次 smoke 曾发现逐位 RGB 校验差异；加入 CUDA 确定性约束后单图 smoke 重复通过。CLIC 全分辨率最初因同一进程指标模型驻留导致 VAE 解码 OOM；最终 pilot 在解码模型进程中不加载指标，并在扩散采样后释放 conditioning。最终 8 图全部完成，没有静默缩放或裁切。
- 指标在所有 codec 候选选择与 RGB8 记录冻结之后才计算。LPIPS/DISTS/MS-SSIM 在 CPU，PieAPP 使用 Stage 43 锁定的权重及 64×64、stride 27、无 padding 的全分辨率 RGB8 patch 聚合。

## 可复核入口

**本地只读复核**：从仓库根目录运行以下命令，需要 Pillow 和上面的 `pilot03/` 归档。归档未进入 Git；没有归档时测试会跳过，不能算作复核通过。

```bash
source env.sh
.local_env/cpu37/bin/python -I -B -m unittest discover -s tests -p 'test_44_diffeic_archive.py' -v
```

[归档测试](tests/test_44_diffeic_archive.py) 校验完成清单、运行锁、runner 和 helper 摘要、逐图记录、码流字节与 bpp、RGB8 指纹和评分文件，并从逐图评分重算上表。它不重新解码或推理。`postselect.json` 通过摘要指向 `complete.json`；评分脚本本身不在原 codec 锁内。

**如需另跑八图**：早期 [v1 预检脚本](src/44_diffeic_cross_model_pilot.py) 的 `run` 有意拒绝加载模型。实际执行使用 [v2 runner](src/44_run_diffeic.py) 和[后选择评分脚本](src/44_diffeic_postselect.py)。在配好 CUDA 和指标权重的主机上，将变量指向已核验的 DiffEIC 源码导出、权重目录、含源图和 `sources.json` 的 Stage 42 输入目录、Torch 缓存及 PieAPP 权重。`RUN` 必须是全新目录，不得指向已完成归档。

```bash
set -eu
: "${RUN:?}" "${REPO:?}" "${WEIGHTS:?}" "${INPUTS:?}" "${TORCH_HOME:?}" "${PIEAPP:?}"
mkdir "$RUN"
args=(--repo "$REPO" --weights "$WEIGHTS" --inputs "$INPUTS" --torch-home "$TORCH_HOME" --pieapp "$PIEAPP")
python3 -I -B src/44_run_diffeic.py "${args[@]}" --out "$RUN/smoke"
python3 -I -B src/44_run_diffeic.py "${args[@]}" --smoke "$RUN/smoke" --out "$RUN/pilot"
python3 -I -B src/44_diffeic_postselect.py --pilot "$RUN/pilot" --inputs "$INPUTS" \
  --torch-home "$TORCH_HOME" --pieapp "$PIEAPP" --gate-script src/44_diffeic_cross_model_pilot.py \
  --pie-script src/43_onedc_independent_perceptual.py --out "$RUN/pilot/postselect.json"
```

八图运行须复现 `BSDS500_00` 单图 smoke 的三臂码流和 RGB8 摘要。以上命令不适用于 [Stage 44b 的 30 图复验](research/handoff.md#stage-44b)。

## 结论边界

这次只证明在所选 checkpoint/单速率/小样本上，Native 与 SQ02 编解码可执行、信令可计入，并完成了独立后选择评分。它不是预注册的架构泛化检验；小样本、两张码率不匹配、跨指标方向冲突且 CLIC 匹配 n=2。当前应报告“跨架构收益未确立”，不能将其说成正面迁移证据，也不能从这里推断人类偏好。若要进一步验证，应另起锁定 run，扩大来源与速率，预设指标优先级和统计分析，再考虑多 checkpoint/seed。
