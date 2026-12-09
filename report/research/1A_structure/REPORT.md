# 1A：RLVR 问题结构——为什么 rollout 分配规则没有提升准确率，什么可能有用

标记说明：[正文]=读过 arXiv/会议页的正文或表格；[摘要]=只读过摘要或会议页；[二手]=只见搜索摘要或第三方总结，数字未核对原文；[自推]=本报告自己的推导，没有论文直接支持，需要实验验证。
本报告没有看你们的代码和日志。凡涉及你们的实现（是否 std 归一化、master weight 精度、old logprob 来源）都是待确认项。

## 0. 核心判断（综合推断，不是已证结论）

1. **你们的 null 大概率是"效应小 + 功效不足"，不是"效应为零"。** 3 vs 3 seed、seed SD=0.5 时，80% 功效的最小可检出差约 1.5 分 [自推]。组均值 37.9–39.0 与真实 +0.5 左右的效应相容。
2. **分配规则只调梯度信噪比，不增加步数。** Adam 对梯度尺度不变，步长由 lr 决定，200 步的路程上限是固定的。若梯度由噪声主导，漂移速度约 ∝ √(有效组数)：历史后验选择约 √(70.4/50.5)=1.18×，动态采样约 √(100/50.5)=1.41×，相当于 236 / 282 个基线步 [自推]。所以预测增益 ≈ 基线曲线在 200→236/282 步的增量。
3. **这个模型的增益大部分是"与具体 prompt 无关的共享方向"（格式、代码式推理、锐化）。** 见 B 节：单个样本就能达到 1.2k 样本的效果。共享方向任何 mixed 组都能提供，换 prompt 不改变方向。
4. **greedy 比 T=1 均值迟钝得多。** T=1 的提升很多来自清理尾部，而这不翻转 argmax（D 节）。
5. **36% 全错组里，真正 p≈0 的部分不是分配能救的。** 自身梯度项 ∝ p(1-p)→0，只能靠跨 prompt 迁移或外部信息（提示）。

## 1. Key findings

### A. RLVR 是增能力还是锐化
- 小 k 时 RLVR 胜，大 k 时 base 胜，能力边界常随训练收窄；六种 RLVR 算法表现相近 [摘要]。Does RL Really Incentivize Reasoning Capacity…（Yue et al., 2025）https://arxiv.org/abs/2504.13837
- 反方：用 CoT-Pass@K（同时看推理过程）时，RLVR 扩展了边界，且这种激励在训练早期出现 [摘要]。Wen et al., 2025 https://arxiv.org/abs/2506.14245
- 被观测到的支持集，收缩多于扩张；部分模型 token 熵上升而最终答案熵下降 [摘要]，所以应监控**答案级熵**而不是 token 熵。The Invisible Leash（Wu et al., 2025, v5 2026）https://arxiv.org/abs/2507.14843
- Qwen2.5-Math-7B、MATH 8 rollouts：训练集成功率 68.69→77.06，而验证 Pass@1 约第 5 epoch 后停在 72% 左右；265 个 base 未解题中 26.4% 在 epoch 2 进入 Pass@256 边界，到 epoch 20 只剩 14.3%；711 个 base 可解题丢了 21.4% [正文]。Understanding Diversity Collapse…Overtraining（Yuan et al., 2026）https://arxiv.org/abs/2606.15455
- GRPO 主要提升执行稳健性（"temperature distillation"），对全新问题存在 coverage wall [摘要]。Decomposing Elements of Problem Solving（Qin et al., 2025）https://arxiv.org/abs/2505.22756
- 准确率是"获得流 − 回退流"的净值：约 500 道曾解出的题里，GRPO 回退约 190 道 [二手，alphaXiv 页]。Correct-Set Turnover（Qin et al., 2026）https://www.alphaxiv.org/abs/2606.03087

### B. Qwen2.5-Math 特有的结构（与你们同一基座）
- **Qwen2.5-Math-1.5B 上一个样本把 MATH500 从 36.0 提到 73.6，追平 1.2k 子集（73.6）；扣除格式修正后只净增 8.6** [摘要]。由此推算格式约占到 65.0，即总增益的约 77% [自推]。还观察到训练准确率饱和后测试继续上涨。One Training Example（Wang et al., 2025）https://arxiv.org/abs/2504.20571
- 随机奖励在 7B 上 MATH-500 +21.4、错误标签 +24.1、真实奖励 +29.1；gain 难迁移到 Llama3/OLMo2 [摘要]。1.5B 上：强制代码推理提示 36.2→60.4；用代码的回答准确率 52.6、不用 17.2；随机奖励要 100 步后才见效，AMC 只 +4.9 [正文]。Spurious Rewards（Shao et al., 2025）https://arxiv.org/abs/2506.10947
- **关键细节：该文报告关闭 clip、或令 π_θ=π_old 时，随机奖励不再有稳健增益** [正文]。你们每个 rollout batch 只做一次 Adam 更新，比率恒为 1，clip 0.2/0.28 基本不起作用（除非 old logprob 来自推理引擎，有 train/infer 偏差）[自推]。推论：clip-higher 在你们这里是空操作，随机奖励对照应接近零增益。
- clip 偏差在伪奖励下压低熵，但单纯最小化熵不足以带来提升 [摘要]。Exploration v.s. Exploitation（Chen et al., ICLR 2026）https://arxiv.org/abs/2512.16912
- 污染：Qwen2.5-Math-7B 给前 60% 题干能续写后 40%，MATH-500 上 54.6% 精确匹配；在无泄漏的 RandomCalculation 上伪奖励增益消失，真实奖励仍有效 [正文片段]。Reasoning or Memorization?（Wu et al., 2025）https://arxiv.org/abs/2507.10532

### C. 熵塌缩与性能上限
- R=−a·e^H+b；11 个 run 共 2400 步，前 200 步完成约 73% 熵损失和 76% 性能增益；**GRPO/RLOO/PRIME 落在同一条拟合曲线，a、b 依赖数据而非算法** [正文]。Clip-Cov/KL-Cov 约 +2.0（7B）、+6.4（32B），未测更小模型 [正文]。Entropy Mechanism（Cui et al., 2025）https://arxiv.org/abs/2505.22617
- 熵奖励、提高 clip 上界、直接优化 pass@k 都未解决难题的可解性：它们都依赖至少采到一条正确 rollout [正文]。POPE（Qu et al., 2026）https://arxiv.org/abs/2601.18779

### D. greedy 与 T=1 的差异
- **最直接的证据：Qwen2.5-Math-7B-Instruct 经 PPO 后，MATH 的 T=1 从 52.76 升到 81.22（+28.46），greedy 从 83.30 到 83.38（+0.08）**；1.5B-Instruct：T=1 72.05→74.63，greedy 76.00→76.78 [正文表 2]。这是 Instruct 模型加稠密奖励，不是 base；我没找到 Qwen2.5-Math-1.5B base 的 T=1 vs greedy 直接数据。On Designing Effective RL Reward（Gao et al., 2024）https://arxiv.org/abs/2410.15115
- 基于 base 似然的序列级锐化采样可接近甚至超过 RL，且不塌缩多样性 [摘要]：序列级锐化不等于 token 级降温，greedy 也不等于序列众数。Reasoning with Sampling（Karan & Du, 2025）https://arxiv.org/abs/2510.14901
- 仅以 maj@n 为监督也能超过初始 maj@n [二手]。TTRL（Zuo et al., 2025）https://arxiv.org/abs/2504.16084 。maj@k 作为 greedy 上限的**定理未找到**，下面只把它当经验代理。

### E. per-prompt 动力学
- 输入的奖励标准差小时期望梯度消失，即使均值离最优很远；Adam 不能修复；少量 SFT 是最有效的补救 [二手，多处一致]。Vanishing Gradients（Razin et al., ICLR 2024）https://arxiv.org/abs/2310.20703
- softmax PG 的逃逸时间约反比于最优动作概率 [二手，NeurIPS 审稿页]。Escaping the Gravitational Pull of Softmax（NeurIPS 2020）https://proceedings.neurips.cc/paper/2020/file/f1cf2a082126bf02de0b307778ce73a7-Review.html
- 理论模型：RLVR 把概率质量移向高成功率推理模式，各模式自身成功率基本不变；弱模型优化慢 [二手，tabular 简化]。Chen et al., 2025 https://arxiv.org/abs/2506.04695 。GRPO 成功率递推有高于初始值的不动点 [摘要]。Mroueh, 2025 https://arxiv.org/abs/2503.06639
- [自推] 记 z=logit p，用 NTK 近似：dz_i/dt = Σ_j w_j K_ij。无 std 归一化时自身项 ∝ p(1-p)；std 归一化时 ∝ √(p(1-p))；p→0 时只剩跨 prompt 项。G=8 下全错概率：p=.05 为 .66，p=.1 为 .43，p=.2 为 .17。所以**全错组不等于 p≈0**，且 p<0.09 时大约一半以上的组无信号。
- mixed 组率在 p_c≈ln2/G 附近急升（G=8 时 0.087）；按 G 调度报告 MATH-500 +4.2–5.3 [摘要，会议页，未找到 arXiv]。Capability Frontier of GRPO（Redrouthu & Stokes, NeurIPS 2026）https://neurips.cc/virtual/2026/poster/152642
- "不可学"prompt 的梯度相似度更低 [二手]（Chen et al., ICML 2026, https://arxiv.org/abs/2605.16787）；但复核发现它们仍以约 1/3 速率提升（0.0422 vs 0.1119 /100 步），且标签极不稳定：N=8 时 Jaccard 约 0.63，N=16 约 0.73，到 0.90 需约 242 次采样 [摘要页，Qwen2.5-0.5B]。Unlearnable, or Unmeasured?（Chakma et al., 2026）https://alphaxiv.org/abs/2609.40115v1
- 难度效应非单调：中等最稳；过难信号弱，还可能诱发重复答案、跳步 [摘要]。Cheng et al., 2026 https://arxiv.org/abs/2605.28388
- ray interference：混入简单题让硬题学得更慢，pass@1 8.22 vs 13.55（Qwen3-4B-Instruct）[正文]。POPE 同上。

### F. 优化与噪声
- RL 中动量与当前梯度余弦约 −0.007，SFT 约 0.997；√v 的离散度 SFT 约为 RL 的 22 倍；SGD 可匹敌 AdamW [正文]。Do We Need Adam?（Mukherjee et al., 2026）https://arxiv.org/abs/2602.07729 。这是"逐步梯度以噪声为主"的强证据。
- GRPO 梯度噪声主要来自 prompt 内，有效批量约为 B×K [摘要]。Critical Batch Size（Bansal et al., ICML 2026 workshop）https://icml.cc/virtual/2026/72312
- **RLVR 权重/对数概率近似线性演化（中位 R² 约 0.8，SFT 约 0.43），SGD 同样如此；在 lr 1e-6 下可外推，周期性 re-grounding 在 200–1200 步匹配预算下平均 +2.3%–6.3%（相对），logit 外推平均 0.4479→0.4667；lr 1e-5 不稳定** [正文]。模型是 R1-Distill 等，评测是采样，不是 Qwen2.5-Math base + greedy。Not All Steps are Informative（Wang et al., 2026）https://arxiv.org/abs/2601.04537 。注意：纯随机游走也有不低的线性拟合 R² [自推]，真正的证据是外推后性能上升。
- 约 99% 的逐步权重更新在 bf16 cast 后不可见 [摘要]。Miahi & Belilovsky, 2026 https://arxiv.org/abs/2602.03839
- ScaleRL：loss 聚合、归一化、课程等主要改效率而非渐近值；FP32 logits 把 A 从约 0.52 提到 0.61 [二手]。https://arxiv.org/abs/2510.13786 。Prompt Replay 早期更快，随后与基线收敛 [摘要]。https://arxiv.org/abs/2603.21177

## 2. Candidate ideas（按性价比排序）

**I1. 冻结 checkpoint 诊断包（先做，决定其余方向）**
- 内容：对 base / step100 / step200，在验证集上算 T=1 mean@32、greedy、maj@32、pass@32、答案级熵；按 q_i 分箱统计 greedy 翻转；3 个 seed 间的 greedy 不一致率；cos(Δθ_seed1, Δθ_seed2)。
- 为什么：maj@32−greedy 是锐化余量的经验代理。余量小，就是到顶了，需要新信息（I5）；余量大，就是步数/方向问题（I2–I4）。cos 直接给出信噪比；seed SD=0.5 且翻转独立时，只对应约 2.5% 题目不一致 [自推]，实测可校验。
- 工作量 3–5 小时；风险低；需要 checkpoints 和约 500×32×3 次生成。

**I2. 判定"步数受限"：基线续跑到 300–400 步，加 lr 3e-6 一组（1–2 seed）**
- 为什么：直接检验第 0 节第 2 条。若 200→280 步的增量 <0.5，就解释了全部四个 null，且下一条分配规则也不必试。lr 3e-6 若超过所有分配规则，是最有力的 WHY 证据。我没有找到 Qwen2.5-Math 上 GRPO 1e-6/3e-6 的直接扫描（未核实）。
- 工作量：人工 1 小时 + 2–3 个 run；风险低（作为诊断）。需要确认这是否违反题设；即使违反，也可作分析实验。

**I3. 格式奖励对照（只奖励非空 \boxed，200 步）**
- 为什么：量化 38.3 中有多少与正确性无关。随机奖励在你们的严格 on-policy 下预计近零，信息量较低；若非零，说明 old logprob 有偏差，值得查。
- 工作量：改奖励 0.5 小时 + 1–2 个 run；风险低；需要 base 的 greedy 分数（题面没给）。

**I4. 权重外推（零训练）+ 多 seed Δ 平均**
- 内容：θ = θ0 + β(θ200−θ0)，β∈{1.25,1.5,2,3}；再试 θ100→θ200 为锚点。诊断版：先平均 3 个 seed 的 Δ 再外推（3× rollout，不算公平对比，但能测噪声份额）。
- 为什么：你们处于 lr 1e-6、纯 on-policy、仍在上升的早期段，正是线性论文的区间；不增加 optimizer 步，也不增加 token。单 seed 的公平版本才是可报告的结果。
- 工作量 2–4 小时；风险低到中（基座和指标未被验证过）；需要在非验证的 held-out 子集上选 β，否则是在 500 题上调参。

**I5. 只对 p≈0 的 prompt 加提示（NuRL / POPE / Scaf-GRPO 式）**
- 内容：对全错且历史后验 p 很低的题，在 prompt 中注入提示或短解答前缀，rollout 仍 on-policy，提示不作训练目标；POPE 用 1:1 混合有/无提示。MATH 子集用官方解答前缀；DAPO-Math 只有答案，要自生成提示（NuRL）。
- 为什么：这是唯一给这部分题注入新信息的路线；可复用你们的历史后验基础设施。
- 证据（要打折）：Qwen2.5-Math-1.5B 上 Scaf-GRPO 平均 37.6→41.5，但 MATH-500 只 72.2→73.4，增益主要在 AIME/AMC 小集，用的是 best checkpoint，且提示来自 DeepSeek-R1 [正文] https://arxiv.org/abs/2510.19807 。NuRL 指出提示在 GRPO 收敛后、稀疏使用时最好 [摘要] https://arxiv.org/abs/2509.25666 ，而你们 200 步未必收敛。QuestA（ICLR 2026）[二手] https://iclr.cc/virtual/2026/poster/10011647
- 工作量 10–20 小时 + 3-seed runs；风险中到高；需要提示数据，并确认题设允许外部信息。

**I6. 周期性 re-grounding（m 步 RL + 一次外推跳跃）**
- 内容：如每 50 步按 β 外推一次，再继续 RL，保持 200 次 Adam 更新。
- 为什么：如果 I4 有效，这是把外推放进训练的版本；RL 段可纠正外推误差。注意 Adam 状态在跳跃后的处理未知。
- 工作量 4–8 小时；风险中；前置条件是 I4 成功。

**I7. 让全错组也产生梯度：加权负样本 / 固定基线优势**
- 内容：A=2r−1（不做组中心化），或下调正样本权重。
- 为什么：0 额外 token，全部 128 组都有信号；压低错误众数正是翻转 greedy 所需的操作 [自推]。NSR 在 Qwen2.5-Math-7B 上全 k 范围有效 [摘要] https://arxiv.org/abs/2506.01347 。Sign 优势 GSM8K 73.8 vs 28.4（G=4，MATH-500 迁移功效不足）[摘要] https://arxiv.org/abs/2605.07689 。
- 工作量 2 小时 + 3-seed runs；风险中到高：无基线时方差上升，且这个大增益是 G=4 单一设置，作者自己归因于搜索压缩而非容量扩展。

**I8. 降低 rollout 尾部（T<1 或 top-p）——仅当题设允许改 T**
- 为什么：若 T=1 的梯度大量花在清理不影响 argmax 的尾部（D 节），近众数采样会把梯度集中到真正的分支决策上 [自推，未找到直接论文]。已有温度研究看的是更高温度和采样指标 [正文] https://arxiv.org/abs/2510.08892 ，不能回答这个问题。
- 工作量 1 小时 + 2–3 个 run；风险中到高：探索减少，全错组可能增多。logprob 必须按同一分布计算。

## 3. Pitfalls and known negative results

- **不要拿文献的分配增益直接对标。** Knapsack RL 报告 +2–4 分，但设置是 1000 步、256×8、avg@16，未报告 seed 或方差，且无 Qwen2.5-Math-1.5B [正文] https://arxiv.org/abs/2509.25849 。你们是 200 步、greedy、3 seed。指标和步数都不同，结论不冲突。Capability Frontier 的 +4.2–5.3 只看到会议页，也未核对设置。
- **在做 I1/I2 之前不要试第五条分配规则。** 按第 0 节的分析，它受同一上限约束。
- **历史后验的统计量很弱。** 200×128/10.6k≈2.4 epoch，每题平均只有约 2 次访问、16 条 rollout [自推]，对照上面的 Jaccard 约 0.73，p≈0 标签相当不可靠。I5 选题时要预期到这一点。
- **保熵方法在此大概率不是瓶颈。** Clip-Cov/KL-Cov 没测过 1.5B，证据来自 2400 步长训；你们只有 200 步。clip 类手段在严格 on-policy 下还可能根本不生效。熵-性能曲线也不随算法变化。
- **pass@k 目标解决不了 p≈0**（POPE）。为 pass@k 设计的门控会降低 Pass@1（2606.15455 自述的局限）。你们的指标是 greedy，这条路不对口。
- **OPSD（特权信息自蒸馏）风险高。** 综述称塌缩是其主导失效模式 [摘要] https://arxiv.org/abs/2608.25936 ；另一批评称其 token 分数在 AIME 2025 上区分对错接近随机（AUC=0.505），训练配置 Avg@4 仅 24.2–33.9，而 outcome-only GRPO 为 64.2 [摘要] https://arxiv.org/abs/2608.09263 。
- **只在 Qwen2.5-Math 上的结论不可靠。** Spurious Rewards 和污染论文都建议换模型族或干净基准。写进论文的结论最好加一个非 Qwen 基座或无污染子集。
- **提取器差异会伪装成能力增益。** base 和 RL 模型必须用同一抽取器；"Same Answer, New Box"（只见博客总结，未找到原文，未核实）报告严格 \boxed 抽取会夸大增益。
- **不要在 500 题上挑 checkpoint 或 β。** 单模型准确率的二项 SE 约 2.2 分；两模型配对比较时，5% 题目不一致对应 SE 约 1.0 分 [自推]。seed SD 只反映训练噪声，不反映验证集抽样噪声。应报告配对检验，并另留 held-out。
- **检查 master weight 精度。** lr 1e-6 时，量级 0.02 的权重，一步只有 bf16 ulp 的约 1/122 [自推]。如果是纯 bf16 优化器状态或参数，更新会被舍入吃掉。若为 fp32 master 则无此问题，但 rollout 引擎看到的权重仍是阶梯式变化。
- **未能核实的项：** 没有找到在 greedy 指标下比较分配规则的对照研究；没有找到 per-prompt 通过率分布形状（U 形）的直接论文；Adam 与零优势组相互作用未见专门测量，第 0 节第 2 条的 √ 律是我的近似，且假设噪声主导、组间独立。
