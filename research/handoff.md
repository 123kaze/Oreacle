# 研究断点与接手顺序

状态日期：2026-12-20。

## 当前断点

| 阶段 | 最近已核验状态 | 下一项证据 |
| --- | --- | --- |
| Stage 38 | 285/285 条记录；本地数值复算完整通过（[V-20261219-01](evidence.md#v-20261219-01--e38-数值重算)） | 保留正式基准及固定协议。 |
| Stage 39 | 已完成事后分析，CSV 与 manifest 保存在本地 | 沿用探索性口径，不用于重选正式候选。 |
| Stage 41 | λ=1.8、2.9、4.6 各 60/60；主机队列退出码 0，180 条记录与 1,080 条最终码流已下载并核验 | [报告](../Stage39_41.md#6-stage-41-实际完成的独立来源与多种子实验2026-12-19) 和本地 `summary_local.json` 含各种子、数据集、有效候选和实际搜索成本。 |
| Stage 42 | λ=1.8、2.9、4.6 各 60/60；队列退出码 0，已核验 180 条记录与主机保留的 1,080 条最终码流 | [结果、成本和复算方法](../Stage42.md)；不修改冻结锁、不重选来源。 |
| Stage 43 独立感知评价 | [PieAPP 报告](../Stage43.md)；三档 60/60，队列退出码 0，1,080/1,080 个评分与 RGB8 指纹核验通过 | 主种子相对 Global14 ΔPieAPP = −0.000542，95% 区间 [−0.012168, +0.010807]，跨零；PieAPP 支持弱方向性一致，不构成稳定显著收益。 |

## Stage 41 已完成材料

实验主机根目录的 `stage41-confirm-v1-fFaBdL/` 含 `inputs/sources.json`、`src/`、`results/locked.json`、`results/<λ>/<dataset>/<image>/record.json`、最终 `.bin`、每档 `complete.json` 和 `queue.log`。2026-12-19 恢复实验任务后已将这些材料保存在本地 `outputs/results/stage41-confirm-v1-fFaBdL/`，完整校验 180 条记录、1,080 条最终码流摘要、实际字节与 bpp 及 J 算术。主种子源图平均 ΔJ = −0.004156，区间 [−0.004661, −0.003671]；四种子汇总见 `summary_local.json`。最终码流独立解码验证由正式 runner 执行；本次数值与文件完整性复核未在本机重解码。

## Stage 42 冻结输入、代码与归档

- 运行：[42_onedc_budget_matched.py](../src/42_onedc_budget_matched.py)、[run_stage42.sh](../src/run_stage42.sh)。新运行需独立目录、三档官方 checkpoint、OneDC、VAE、指标环境和 CUDA。Stage 41/42 使用 `82da2c1` 的 `src/38_onedc_benchmark.py` 和 `src/38_onedc_protocol.py`；当前分支同名文件因后续 Stage 38 整理已不同。用 `git show 82da2c1:src/<file>` 恢复到隔离目录，不替换工作树源码，并按各自运行锁的 `code` 表逐项核哈希。其余 Stage 42 已锁脚本与当前工作树一致。
- 来源清单 SHA-256 `d5f8a09c821a1424b3b673efdfa9724f8e66f02c81e6b681aa694ed068ea9eb4`；Stage 42 runner SHA-256 `8989b3966457b00d06a497904981202b25cfc177508ee33b0a423e86fbf22963`。最终输入保留于本地 `.local_env/onedc-exp/budget42-final-20261219/`；已确认与 Stage 41 无精确 RGB 重复。旧来源清单及档案保留。
- 主机隔离目录 `stage42-budget-v1-20261219/` 已完成，不重复启动。锁对象 SHA-256 `ce344daa92d6170ab2fc425f36bc64a84abf96cec8ec25667f3fe4e7d1c1ecb0`。最终码流保留在实验主机，不进 Git。
- 本地档案 `outputs/results/stage42-budget-v1-20261219-kkJq9Z/` 保留来源清单、运行锁、三份完成标记、180 条原始记录、GPU 汇总及退出日志，不含图像、模型及码流二进制。`summary_local.json` 是 [42_onedc_results.py](../src/42_onedc_results.py) 的复算产物，含各分层的候选多样性、计时和两种 BD-rate 插值，详见 [Stage 42](../Stage42.md)。

## 后续研究

现有论文证据以 Stage 38 正式基准、Stage 39 回放、Stage 41 不同来源多种子对照、Stage 42 同预算实验和 Stage 43 独立 PieAPP 评价为层次。Stage 43 已完成：三档完成清单、180 条评分记录和 1,080 个胜者 RGB8 指纹核验通过。主种子 PieAPP 相对 Global14 的区间跨零；论文应披露为弱方向性一致而非稳定显著迁移，不推断人类偏好或其他架构泛化。原始 GPU 汇总已归档；若用不同 Python 运行时重算，允许最后浮点舍入位差异，但不应改变报告到三位小数的结果。
