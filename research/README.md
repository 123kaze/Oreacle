# OneDC 科研协作入口

## 当前研究问题

研究类型为实证实验（empirical）。在冻结官方 OneDC 的条件下，使用低信令开销的空间量化候选和逐图真实码流搜索，能否在相近实际码率下改善感知率失真性能？空间动作的收益能否在控制搜索预算后、在独立来源及不同随机种子上保持？

研究主线以 [Stage 39–41 的研究决策](../Stage39_41.md) 为准。早期语义预测与微调探索保留在 [Stage 30 阶段记录](../Stage30_投稿评估与实验计划.md) 和 [早期诊断](../next.md) 中。

## 证据边界与判断标准

- OneDC 搜索采用 `J = LPIPS + DISTS + λ × bpp`，其中 bpp 按原图有效像素和含信令的总字节计算。3 字节协议需要预共享候选库及相应解码器。DiffEIC 的 SQ02 使用另一个 14 字节实验头，仅按完整字节数匹配，选定后才计算指标，不用 OneDC 的 `J`。
- Stage 38 冻结三档官方模型（λ=1.8、2.9、4.6），在 95 张原图上比较六种方法。Stage 39 仅对已有候选记录事后回放；Stage 41 在新的 60 张来源上真实编码验证。
- [Stage 42](../Stage42.md) 在另 60 张原图上完成同操作预算对照。主种子相对全局搜索三率配对平均 ΔJ = −0.004267，95% 区间 [−0.004942, −0.003583]，60/60 张源图平均改善。相同操作次数不是等时保证；实测两臂搜索时间接近，空间搜索有更多不同的码率可行重建。
- [Stage 45](../Stage45.md) 复用 Stage 42 的 60 张源图，在统一 FP32 步长路径重跑 Global/Spatial × Q8/Q14。Spatial-Q14 相对 Global-Q14 的三档平均 ΔJ 为 −0.002763，95% 配对区间 [−0.003347, −0.002196]，55/60 张改善。候选数相同的子集为事后检查，不是新测试集或独立感知检验。
- 三点 BD-rate 需共同失真支持区间，报告 PCHIP 与 log-linear；同一原图的三码率属于重复测量。真实码流审计、数值复算和独立感知评价各自提供不同证据。
- Kodak 保留为测试集。Stage 31 已用过全部 800 张 DIV2K 训练源图。独立性以实际历史与 RGB 身份筛查范围为限。LPIPS 和 DISTS 已用于候选选择；Stage 43 的 PieAPP 结果对主种子相对 Global14 为 Δ −0.000542、95% 区间 [−0.012168, +0.010807]，跨零。它是独立指标验证，不是人类主观实验。

## 从哪里开始

| 内容 | 入口 |
| --- | --- |
| 当前证据、负结果与复核记录 | [evidence.md](evidence.md) |
| 当前断点与下一次实验 | [handoff.md](handoff.md) |
| Stage 37B/38 冻结协议及结果 | [Stage37B_38.md](../Stage37B_38.md) |
| Stage 39 回放、Stage 41 多种子确认及独立评价计划 | [Stage39_41.md](../Stage39_41.md) |
| Stage 42 同操作预算对照、时间与复算 | [Stage42.md](../Stage42.md) |
| Stage 42b 已测候选池离线预算消融（不测速） | [Stage42b.md](../Stage42b.md) |
| Stage 43 独立感知评价协议、结果与限制 | [Stage43.md](../Stage43.md) |
| Stage 44 DiffEIC 八图试验：6/8 匹配，指标方向不一致 | [Stage44.md](../Stage44.md) |
| Stage 44b 另选 30 图：输入已核验，尚无编解码与评分结果 | [交接与选图命令](handoff.md#stage-44b) |
| Stage 45 细网格等预算消融、置信区间与归档复核 | [Stage45.md](../Stage45.md) · [源码快照](../src/stage45/) · [主机依赖](handoff.md#stage-45) |
| Stage 38 公开数值复算包 | [README.txt](../outputs/results/stage38-audit-9dfa86d8/README.txt) |
| 完整运行环境和实验入口 | [CLAUDE.md](../CLAUDE.md) 与 [AGENTS.md](../AGENTS.md) |
| 当前确认与同预算脚本 | [Stage 41](../src/41_onedc_confirmation.py)、[Stage 42](../src/42_onedc_budget_matched.py) |

## 本地复核

从仓库根目录执行。Python 3.9+ 标准库足够复算 Stage 38 数值；无需联网、GPU 或模型加载。

```bash
(cd outputs/results/stage38-audit-9dfa86d8 && shasum -a 256 -c SHA256SUMS)
python3 -I outputs/results/stage38-audit-9dfa86d8/recompute.py
```

期望结果为 295 个文件摘要一致，285 条图像×码率记录及原始 54 个均值工作点与 30 组 BD-rate 对照验证通过，另输出含宏平均的 40 行区间 CSV。完整标准、统计方法及限制见包内 README。所需原始图像、码流、模型与 CUDA 指标权重另由 GPU 实验环境提供；复算包只能核对已测数值。公开数据与模型的许可、模型分发条件以及主观评价的实际授权待投稿前逐项核实。

## 记录约定

后续实验在独立运行目录保存冻结协议、输入身份、代码与权重摘要、环境、种子、预算、实际指标、码流核验、失败及完成标记。在证据账本补充稳定 ID 和产物索引，在交接页更新断点。沿用现有阶段报告加详表；历史记录保留。未经用户授权无需连接实验主机或运行长任务。
