# 研究证据账本

更新日期：2026-12-24。历史记录的详细口径、逐项指标和限制以所链接的原始报告和锁为准。

## 实验主张与证据

| ID | 主张或研究问题 | 来源与证据状态 | 解释边界 |
| --- | --- | --- | --- |
| E30 | 简单语义分配及微调尚未稳定改善感知率失真 | [Stage 30](../Stage30_投稿评估与实验计划.md)，历史开发实验 | 保存微调负结果和 Oracle 的侧信息限制，不能作为最终独立测试。 |
| E37B | 学习型 Top-4 是否满足保留收益和加速要求 | [Stage 37B](../Stage37B_38.md#stage-37b排序器取舍)，一次性 Confirm16；学习版收益保留 61.18%，固定版 62.71% | 学习版未达到 80% 门槛，且平均慢于固定版 0.466 秒；保留拒绝决定。 |
| E38 | 低信令空间候选搜索能改善冻结 OneDC 的感知 RD | [Stage 38 报告](../Stage37B_38.md)、[冻结记录与独立复算包](../outputs/results/stage38-audit-9dfa86d8/README.txt)，已完成且数值复核通过 | 95 张源图、285 条图像×码率重复测量记录。R16、S16、Fixed4 的数据集均值 LPIPS/DISTS 三点 BD-rate 均为负，两种插值符号一致。收益主要在 DISTS，编码搜索较昂贵。R16 与 S16 的九组单档 J 比较区间跨零。 |
| E39 | 候选互补性、随机子集预算与跨指标选择 | [Stage 39](../Stage39_41.md#2-stage-39只读回放不新增编解码实验)、分析清单在本地 `outputs/results/stage39-posthoc-v1/stage39_manifest.json`，已完成的事后分析 | R14 相对 Native 的宏平均 LPIPS/DISTS BD-rate 为 −1.50%/−13.01%。13 个固定随机模板中 0/13 有正的单独平均 J 收益，逐图选优有收益。既有选择偏差；无新编解码或独立计时证据。 |
| E40 | 新来源的 RGB 身份独立性 | [来源制备脚本](../src/40_onedc_sources.py)、`.local_env/onedc-exp/confirm40-v1/sources.json`，已制备 30 张 BSDS500 test 与 30 张 CLIC Mobile Validation 2020；Stage 41 已使用 | 从 965 个已记录历史 RGB 身份中排除精确重复，并进行新集合内部 dHash 筛查；不涵盖官方模型预训练的全部可能来源。旧报告中的独立感知评价计划是另一待完成事项。 |
| E41 | 多种子空间搜索在新增来源上的表现 | [Stage 41 报告](../Stage39_41.md#6-stage-41-实际完成的独立来源与多种子实验2026-12-19)；三档各 60 条记录及 1,080 条最终码流已通过摘要和码率算术复核 | Native、Global14 与四套 R14 种子。主种子三档源图配对平均 ΔJ = −0.004156，95% 区间 [−0.004661, −0.003671]，60/60 张源图改善；其余三种子区间也均为负。Global14 的有效重建数和试编次数较少，等操作预算优势仍由 Stage 42 检验。 |
| E42 | 等编码、等候选解码数时空间搜索是否仍有收益 | [Stage 42 报告](../Stage42.md)、[复算脚本](../src/42_onedc_results.py)；三档 180/180 条记录与 1,080 条最终码流核验通过 | 预设主种子相对全局对照 ΔJ = −0.004267，95% 源图配对区间 [−0.004942, −0.003583]，60/60 张三档平均改善。两臂时长接近，空间搜索产出更多不同的码率可行重建。不外推到其他搜索规则、指标或架构。 |
| E42b | 缩小已解码候选的选择范围有何影响 | [离线分析](../Stage42b.md)、[精确复算脚本](../src/42b_onedc_selection_budget.py)；复用 E42 的 180 条记录 | `k=1` 的 ΔJ = −0.000110，95% 区间 [−0.000594, +0.000405]；`k=2,4,8,14` 各自区间均低于零。子集无可行候选时回退 Native；不能单独归因于空间变化，也不代表实测加速。 |
| E43 | 收益能否迁移到未参与候选选择的评价 | [Stage 43 独立感知报告](../Stage43.md)，1,080/1,080 个胜者评分完成 | 固定 PieAPP 权重及全分辨率补丁评分。主种子相对 Global14 的三档源图平均 Δ = −0.000542，95% 区间 [−0.012168, +0.010807]，宏平均 BD-rate −1.02%/−0.38%，区间跨零。支持弱方向性一致，不支持稳定显著的独立指标优势；人类偏好仍需另行实证。 |
| E44 | OneDC 的固定空间 SQ02 是否能迁移到 DiffEIC | [Stage 44 pilot](../Stage44.md)，DiffEIC 1_2_4、8 张固定身份来源、8/8 完整码流和 RGB8 解码记录、8/8 后选择指标 | 熵 SQ02−Uniform 的字节差为 `0,0,0,−4,+16,−8,+8,+12` B；仅 6/8 在 ±8 B 带内。匹配 n=6 均值 ΔLPIPS +0.001143、ΔDISTS −0.001547、ΔPieAPP −0.040565、ΔPSNR −0.1363 dB、ΔMS-SSIM −0.005335。跨指标混合、CLIC 匹配 n=2；不构成稳健跨架构收益证据。 |

## 输入、版本与可追踪材料

- E38 原始锁 ID：`9dfa86d8c74f788af93725fbd79c047a09de67cad4df4b872b3422a16a3d4574`。代码快照 `82da2c1`，报告 `e4e94ce`，逐图数值复算包 `f10e104`。节选协议、完整记录和校验清单位于 [归档包](../outputs/results/stage38-audit-9dfa86d8/README.txt)。来源清单包含 RGB 身份及原始尺寸；官方权重和配置摘要见协议。原图、码流二进制、权重与全部重建图需在实验主机核验。
- E39 本地分析清单记录源实验锁、代码及源文件摘要、10,000 次配对 bootstrap 和固定种子。产物位于 `outputs/results/stage39-posthoc-v1/`，需保留或独立复算，当前不在 Git 的 Stage 38 包内。
- E40/E41 来源清单 SHA-256 `9e3345fe81c64fa02bc33c2a7a7aea47b5f0172d0f75690f607b41676247c25b`；来源脚本记录 BSDS500、CLIC Mobile 官方归档地址和 SHA-256。Stage 41 的主机冻结锁、记录、最终码流和退出日志属于同一个独立目录。2026-12-19 恢复实验任务后已归档至本地 `outputs/results/stage41-confirm-v1-fFaBdL/`，复核完成清单、180 条记录及 1,080 条最终码流文件摘要。汇总见同目录 `summary_local.json`。
- E42 不同来源的 30+30 张图已冻结，正式运行锁与源图清单摘要见 [交接记录](handoff.md)。所用数据集及模型的许可、再分发和引用要求尚待整理核实。
- E44 的忽略归档位于 `outputs/results/stage44-diffeic-pilot-20261220/pilot03/`。DiffEIC checkout、配置和 helper 摘要、固定八图来源身份、完整码流长度与摘要、RGB8 输出摘要、匹配标记和 post-selection 指标均有记录；该归档含生成图和码流，不进入 Git。

## 本次可重复复核记录

### V-20261219-01 · E38 数值重算

- 日期与环境：2026-12-19，本机 macOS，Python 3.9.6 标准库，仓库根目录。输入为已归档的 Stage 38 包，原始锁见 E38。
- 操作：按包内 `SHA256SUMS` 逐文件计算 SHA-256，通过 Python `subprocess` 执行 `python3 -I outputs/results/stage38-audit-9dfa86d8/recompute.py <同一归档目录>`，捕获其 CSV 标准输出并与 `bd_ci_posthoc.csv` 逐行逐字段比较，数值采用相对/绝对容差 `1e-9`。可直接按 [本地复核入口](README.md#本地复核) 重新生成结果。
- 实际结果：295/295 个清单文件一致，285 条记录、54 个 RD 均值工作点及 30 组原始 BD-rate 比较通过；输出 40 行 BD-rate/区间表与归档 CSV 全部一致。退出码 0，总耗时约 3.5 秒。
- 覆盖：独立解析积分、10,000 次图像层配对 bootstrap、记录中的源图身份、率失真算术与归档数值一致性。复核读取原始包并在内存中比较，未覆盖归档文件或生成额外结果。
- 未覆盖：独立编码/解码实际码流与重新测量 LPIPS/DISTS，Stage 42 的同预算实验，以及独立感知、人类偏好和相关工作原文复核。Stage 41 的最终数值聚合另见 V-20261219-02。

### V-20261219-02 · E41 归档复核

- 日期与环境：2026-12-19，本机 Python 标准库；完整实验来自 RTX 4090 D 主机。锁对象 SHA-256 `192155a17635768821dc8d5b0b5c11c8cc4a0a7b6000c68399caee139dee92ab`。
- 已核对所有三个完成清单、180 条记录文件、1,080 条最终码流的字节数与 SHA-256、实际 bpp 和 J 算术；按源图三率配对统计并保存 `summary_local.json`，具体抽样口径见 [Stage 41 报告](../Stage39_41.md)。这是已有完成结果的归档核验，不涉及重新编解码。

### V-20261220-01 · E42 同预算归档复核

- 2026-12-20 完成。正式 GPU 仓内按文件名复查了 1,080 条最终码流的长度与摘要。胜者的独立解码一致性由冻结 runner 核验；复查没有重新编解码。
- 本地 Python 标准库复核了三份完成清单、180 条带锁记录、900 组搜索和 12,600 个候选评分记录。`python3 -I src/42_onedc_results.py <归档目录>` 复算预设主比较并与 GPU 汇总一致，另计算各层三点共同支持区间及 PCHIP、log-linear BD-rate。保留原始档案不覆盖。局限见 [Stage 42](../Stage42.md)。

### V-20261220-02 · E43 独立 PieAPP 归档复核

- 2026-12-20 完成。GPU 队列三档退出码 0；三份完成清单、180 条评分记录和 1,080 个 Stage 42 胜者的 RGB8 摘要链接通过核验。PieAPP 权重 SHA-256 为 `0937b01480c7a637ae3018af755faa8ecde4788b52bb246b7ae62cf96fb6baf0`，评价锁摘要为 `78cbc42ccd12db67312a247d138b744d36210ad6bf8c04350b462251fc084708`。
- 离线汇总复核了固定协议、父记录摘要、三档完成标记、所有评分行和预定分层 bootstrap。由于 macOS 基础 Python 没有 Pillow，使用项目隔离 Python 运行复算；浮点序列的最后若干位可因运行时版本不同而有舍入差异，报告点估计和结论一致。PieAPP 主种子相对 Global14 Δ = −0.000542，95% 区间 [−0.012168, +0.010807]，宏平均 BD-rate −1.02%/−0.38%，区间跨零。

### V-20261220-03 · E44 DiffEIC 八图 pilot 复核

- 固定 BSDS500 4 + CLICMobile 4 张身份核对通过。DiffEIC 发布 merged state 的 SHA-256 为 `bebcdd27450008a323af1672d3dd506b6fbacf9def60dba58299729aa8d1c479`；用既有 `08_diffeic_baseline_smoke.py` 受限 merge 核对 2,154 个 state tensor，逐 tensor bitwise 完全一致。源码 export、config、helper 与 runner 均由 Stage 44 lock 摘要固定。
- RTX 4090 D/CUDA 12.4 上 8/8 Native、UniformSQ02、EntropySQ02 完整码流解码和 RGB8 摘要通过；每个 SQ02 码率含 14B header。Entropy−Uniform 字节差为 `0,0,0,−4,+16,−8,+8,+12`，所以 6/8 匹配 ±8B；两不匹配样本仍保留并单独报告。初次 full-resolution CLIC 试跑在指标模型和 VAE 同驻 GPU 时触发 OOM，最终 protocol 将 codec 与后选择评分分进程并显式释放采样 conditioning；最终八图均完成。
- 后选择评分读取冻结 RGB8；LPIPS/DISTS/MS-SSIM 在 CPU，PieAPP 用 Stage 43 的固定权重/patch 规则。Pilot 完成锁摘要 `da2ceb103dd0806352a8edde123784c9f7171eb1f13f7121a6a02ebc5b38eb0d`；归档完成清单摘要 `5a98a024f377a31f825362d4b8eba8b530dcc284b937380fc0f7e0b9fc3c7285`。已从远端拷回 8 条逐图记录和 postselect JSON 至忽略目录 `outputs/results/stage44-diffeic-pilot-20261220/pilot03/`，并复核 lock、record、stream byte length 与 scoring 完成清单连接。
- 匹配六张的均值 Δ(E−U)：LPIPS `+0.001143`、DISTS `−0.001547`、PieAPP `−0.040565`、PSNR `−0.1363 dB`、MS-SSIM `−0.005335`。没有推断检验；解释限于小型探索 pilot。跨指标不一致，跨架构收益未建立。

### V-20261224-01 · E42b、E44 离线复核与后续输入

- 从 Stage 42 的原始候选记录复算 `k=1,2,4,8,14`。`k=14` 的逐条胜者、ΔJ 和区间与冻结汇总一致；详见 [Stage 42b](../Stage42b.md)。
- [Stage 44 归档测试](../tests/test_44_diffeic_archive.py) 在本地核对了 8 条记录、24 条码流及 24 张 RGB8 重建图，并从评分行复算四组均值。`postselect.json` SHA-256 为 `98e32c4a08cae6ac758dde097599e09ecf395d9316acb1bee62eed11b31675e0`。本次未重跑 GPU 或指标推理。
- [Stage 44b](handoff.md#stage-44b) 的 30 张输入通过尺寸和 RGB 身份核验，与 pilot 八图无精确重复。仅为输入准备，不新增效果证据。

AI 协作记录：`project-harness init research` 整理研究入口与证据索引，执行 Stage 38 数值复核；后续补上 Stage 41/42 归档校验、同预算复算、Stage 43 独立评价、Stage 42b 离线分析、Stage 44 归档复核与 Stage 44b 输入检查。
