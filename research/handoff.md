# 研究断点与接手顺序

状态日期：2026-12-25。

## 当前断点

| 阶段 | 最近已核验状态 | 下一项证据 |
| --- | --- | --- |
| Stage 38 | 285/285 条记录；本地数值复算完整通过（[V-20261219-01](evidence.md#v-20261219-01--e38-数值重算)） | 保留正式基准及固定协议。 |
| Stage 39 | 已完成事后分析，CSV 与 manifest 保存在本地 | 沿用探索性口径，不用于重选正式候选。 |
| Stage 41 | λ=1.8、2.9、4.6 各 60/60；主机队列退出码 0，180 条记录与 1,080 条最终码流已下载并核验 | [报告](../Stage39_41.md#6-stage-41-实际完成的独立来源与多种子实验2026-12-19) 和本地 `summary_local.json` 含各种子、数据集、有效候选和实际搜索成本。 |
| Stage 42 | λ=1.8、2.9、4.6 各 60/60；队列退出码 0，已核验 180 条记录与主机保留的 1,080 条最终码流 | [结果、成本和复算方法](../Stage42.md)；不修改冻结锁、不重选来源。 |
| Stage 42b | [离线预算分析](../Stage42b.md)；已复算 60 图 × 3 档的五个子集大小 | `k=1` 区间跨零，`k=14` 复现 Stage 42。未改变实际编解码预算，不推算加速比。 |
| Stage 43 独立感知评价 | [PieAPP 报告](../Stage43.md)；三档 60/60，队列退出码 0，1,080/1,080 个评分与 RGB8 指纹核验通过 | 主种子相对 Global14 ΔPieAPP = −0.000542，95% 区间 [−0.012168, +0.010807]，跨零；PieAPP 支持弱方向性一致，不构成稳定显著收益。 |
| Stage 44 DiffEIC pilot | [Stage 44](../Stage44.md)；固定 8 张来源，8/8 三臂完整码流、解码和后选择指标完成 | EntropySQ02 相对 UniformSQ02 有 6/8 在 ±8B 匹配带；matched-6 的 LPIPS/MS-SSIM/PSNR 均值变差，DISTS/PieAPP 均值改善。跨指标、跨数据集混合，不能声称架构泛化。归档和复核详情见 E44/V-20261220-03。 |
| [Stage 44b](#stage-44b) | 另选 15 + 15 张图，已逐张核验原图；未完成 GPU 复验 | 先验证运行和评分脚本、冻结新锁，再做单图与 30 图运行。 |
| [Stage 45](#stage-45) | 60 图 × 3 档、四臂搜索、900 份最终码流均已核验；队列退出码 0 | [正式报告](../Stage45.md)。同源图机制消融，不是新测试集。保留冻结归档，不原位重跑。 |

## Stage 41 已完成材料

实验主机根目录的 `stage41-confirm-v1-fFaBdL/` 含 `inputs/sources.json`、`src/`、`results/locked.json`、`results/<λ>/<dataset>/<image>/record.json`、最终 `.bin`、每档 `complete.json` 和 `queue.log`。2026-12-19 恢复实验任务后已将这些材料保存在本地 `outputs/results/stage41-confirm-v1-fFaBdL/`，完整校验 180 条记录、1,080 条最终码流摘要、实际字节与 bpp 及 J 算术。主种子源图平均 ΔJ = −0.004156，区间 [−0.004661, −0.003671]；四种子汇总见 `summary_local.json`。最终码流独立解码验证由正式 runner 执行；本次数值与文件完整性复核未在本机重解码。

## Stage 42 冻结输入、代码与归档

- 运行：[42_onedc_budget_matched.py](../src/42_onedc_budget_matched.py)、[run_stage42.sh](../src/run_stage42.sh)。新运行需独立目录、三档官方 checkpoint、OneDC、VAE、指标环境和 CUDA。Stage 41/42 使用 `82da2c1` 的 `src/38_onedc_benchmark.py` 和 `src/38_onedc_protocol.py`；当前分支同名文件因后续 Stage 38 整理已不同。用 `git show 82da2c1:src/<file>` 恢复到隔离目录，不替换工作树源码，并按各自运行锁的 `code` 表逐项核哈希。其余 Stage 42 已锁脚本与当前工作树一致。
- 来源清单 SHA-256 `d5f8a09c821a1424b3b673efdfa9724f8e66f02c81e6b681aa694ed068ea9eb4`；Stage 42 runner SHA-256 `8989b3966457b00d06a497904981202b25cfc177508ee33b0a423e86fbf22963`。最终输入保留于本地 `.local_env/onedc-exp/budget42-final-20261219/`；已确认与 Stage 41 无精确 RGB 重复。旧来源清单及档案保留。
- 主机隔离目录 `stage42-budget-v1-20261219/` 已完成，不重复启动。锁对象 SHA-256 `ce344daa92d6170ab2fc425f36bc64a84abf96cec8ec25667f3fe4e7d1c1ecb0`。最终码流保留在实验主机，不进 Git。
- 本地档案 `outputs/results/stage42-budget-v1-20261219-kkJq9Z/` 保留来源清单、运行锁、三份完成标记、180 条原始记录、GPU 汇总及退出日志，不含图像、模型及码流二进制。`summary_local.json` 是 [42_onedc_results.py](../src/42_onedc_results.py) 的复算产物，含各分层的候选多样性、计时和两种 BD-rate 插值，详见 [Stage 42](../Stage42.md)。

## Stage 44b

**仅完成输入核验，尚无 30 图 GPU 结果。** [选图规则](../src/44b_diffeic_protocol.py) 从 Stage 42 的 BSDS500、CLICMobile 各取编号 `04..18`，沿用原图尺寸、RGB 身份和种子，不按质量筛选。两组各 15 张，与 Stage 44 的 `00..03` 共 8 张无精确 RGB 重复。“新图”只相对于八图 pilot，不表示从未用于 OneDC。

以下命令使用本地原图核对 30 张 RGB PNG，并在新目录重建清单。若只有归档 `inputs/sources.json`，可改用对应 `--inputs` 目录并加 `--selection-only`，但这不核验像素。

```bash
source env.sh
checkdir=$(mktemp -d outputs/results/stage44b-check.XXXXXXXX)
.local_env/cpu37/bin/python -I -B src/44b_diffeic_sources.py \
  --inputs .local_env/onedc-exp/budget42-final-20261219 --out "$checkdir/sources-44b.json"
shasum -a 256 "$checkdir/sources-44b.json"
```

预期 SHA-256：`9af90706c54350f9f63e05eee77eacd1693dcfa6b3d688defa12b0c5838d4563`。2026-12-24 本地原图校验通过，与 `outputs/results/stage44b-diffeic-20261220/inputs/sources-44b.json` 逐字节一致。原图及清单不入 Git。

**下一步**：另行完成并验证 30 图运行与评分脚本；不要直接使用八图 runner。新目录中先冻结代码、模型、来源和分析规则，再以 `BSDS500_04` 做单图 smoke。全量运行须复现首图三臂码流和 RGB8 摘要，完成后再评分。不得覆盖 `pilot03`。

拟沿用 Stage 44 单速率及 ±8 B 匹配规则，以 PieAPP 为主指标，PSNR、LPIPS、DISTS、MS-SSIM 为次指标。保留全部 30 张并分别报告匹配子集、各数据集及其匹配子集；计划按源图配对 bootstrap 10,000 次（种子 44030，双侧 95% 百分位区间）。这不是已完成的分析或多速率 BD-rate 证据。

## Stage 45

正式归档 `stage45-equal-budget-v1-0e9eDXBk/` 已完成，保留在实验主机。见[报告中的锁和按档复核命令](../Stage45.md#归档与复核)。`results/complete.json` 关联三份 `results/<λ>/complete.json` 和 `results/summary.json`；每档包含 60 个 `<dataset>/<stem>/record.json` 以及每张图的 Native 和四臂最终 `.bin`。只读复核使用原运行目录中的 `src/45_audit.py <λ>`，不要在原目录中运行队列或重新生成汇总。

[五个新增文件](../src/stage45/) 作为一组保存，**不能直接在仓库的 `src/stage45/` 下运行**。冻结快照中的相对路径按主机布局解析，不做格式化或路径替换。源码整理时，`45_codec.py` 和 `smoke_reference.py` 分别与运行时记录的 SHA-256 `98c5cd722533b015f4c213dff0ec73ab606a66cd9a25fdd14296c6c967e3a21c`、`bb3bc59cf4c5f3a3ceecfd08c2f5f4540ed7ff729ed6291fb57048421e443732` 一致；`45_run.py`、`45_audit.py`、`queue.sh` 保留当时传至主机的脚本文本。再次使用前按原锁 `code` 表逐项检查文件，不把 Git 快照视作完整运行归档。

如需独立复验，以下仅描述已完成实验的环境约束，不代表已获得重跑授权：

1. 主机根下保留 `runtime/bin/python`、冻结 OneDC、三档模型、VAE 和指标资产。`queue.sh` 固定了离线缓存路径。需有 `stage41-confirm-v1-fFaBdL/` 的输入及 `stage42-budget-v1-20261219/` 的完整冻结归档。Stage 38 的两个 helper 使用上面的 `82da2c1` 版本。
2. `stage45-budget-smoke-BnKI16fF/` 是在 Stage 41 两图上运行 `budget.py` 后生成的原始参考档，`complete.json` SHA-256 为 `e9ef509e29c7820d6ed6dcabc1a2ff910b14cfcb30a6a3fa7c9338908e563998`。`smoke_reference.py` 是该脚本的副本；单有脚本不能替代 runner 要求的计划、两份原记录及 Native 码流。记录含实测时间，重新生成的烟测不能冒充原摘要。
3. 新实验必须在同一主机根下建**全新**运行目录。将 Stage 42 的 `inputs/` 复制为新目录的 `inputs/`，`results/locked.json` 复制为新目录的 `parent42.json`，将其冻结 `src/*.py` 和上述五个新增文件放入新目录同一层 `src/`，另建空 `results/`。不要复制当前仓库所有 `src/*.py`。在新目录内运行 `bash src/queue.sh`，依次冻结、重放独立烟测、跑三档并分档核验，最后汇总。任何依赖或协议变更都须另立新锁，不能跳过门禁。
