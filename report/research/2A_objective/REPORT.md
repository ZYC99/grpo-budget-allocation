# 2A 目标函数与梯度估计器:w(p) 调研报告(2026-11-07)

标注:**[原文]** 读过论文正文;**[摘要]** 只核到摘要或检索片段;**[推导]** 本报告自行推导或计算,无文献或实验背书;**[估计]** 主观估计。未读项目代码,行数按 verl 标准 `compute_grpo_outcome_advantage` 估算。

**结论**:所有 w(p) 方案在 G=8 下只是 7 个桶权重的小幅调整,你们的 allocation 实验实际已扫过"偏中等难度"一侧。剩下的"偏难题"一侧(MaxRL、pass@k)文献收益主要在 pass@k,且在同系 1.5B 模型上有 pass@1 下降的实测。没有找到把 w(p) 和 greedy 评测联系起来的论文,这是真实空白,也是最值得做的方向(C1)。

## 1. Key findings

### 1.1 统一框架与各方法的 w(p)
- 定义:J=E[g(p)],w(p)=g'(p);因 ∇p=pq(E[S|对]−E[S|错])(q=1−p),组内"梯度质量" m(p)=w·pq。来源:[CurveRL 2026](https://arxiv.org/abs/2605.24331) [原文],[MaxRL 2026](https://arxiv.org/abs/2602.02710) [原文],[Davis & Recht 2025](https://arxiv.org/abs/2510.13651) [摘要](GRPO 对应 arcsin√p,拒绝采样对应 log p)。
- 通用配方:把 GRPO 优势乘以 F'(p̂)√(p̂q̂) 即优化 F(p);上调难题等价于奖励层正则。[Thrampoulidis et al. 2025](https://arxiv.org/abs/2510.23049) [原文]
- CurveRL 明确主张:不存在与目标无关的最优 prompt 权重,最优权重由"提高该 prompt 通过率的边际价值"决定。这意味着 greedy 指标需要自己的 w。

| 方法 | w(p) | 小规模报告结果(原文) | verl 改动 [估计] |
|---|---|---|---|
| REINFORCE/RLOO/[Dr.GRPO](https://arxiv.org/abs/2503.20783) | 1 | 文本无 1.5B 数字;7B 上含 Dr.GRPO 的基线 37.40–38.26,GRPO 37.61(DGPO 表) | 0 行,2 项配置 |
| GRPO | 1/√(pq) | 基线 | - |
| [DGAE/L1 归一](https://arxiv.org/abs/2601.20614)(MAD 代替 std) | 1/(2pq),m 恒定 | Qwen2.5-Math-1.5B 均值 29.39→30.71(含 DQW,230 步,未报 seed) | 3–5 行 |
| [MaxRL](https://arxiv.org/abs/2602.02710) | 1/p;N 样本截断 (1−q^N)/p | Qwen3-1.7B pass@1 16.1→16.9(CurveRL 表);主要收益在 pass@k | 1–3 行 |
| Pass@k([PKPO](https://arxiv.org/abs/2505.15201),[Barakat](https://arxiv.org/abs/2602.21189)) | k·q^(k−1) | Qwen2.5-Math-1.5B-Instruct:pass@8 +1.65,**pass@1 −2.40±0.49**(LoRA,5 runs) | 10–20 行 |
| [RS-GRPO](https://arxiv.org/abs/2509.24261) | (e^β−1)/(β(1+p(e^β−1))) [推导] | Qwen2.5-Math-1.5B:pass@1 21.4→21.3,pass@32 37.5→42.0(β=2) | 3–5 行 |
| skew-R(同 Thrampoulidis) | q/√(pq) | 大 N 时等价 GRPO_K(K=2) | 1 行 |
| [AsymGRPO](https://arxiv.org/abs/2604.04894) | 正 ((q/p)^β₊),负 ((p/q)^β₋) 分离 | Qwen2.5-Math-1.5B 五基准 37.44→39.71(β₊=.9,β₋=.4;lr 2e-6;T=0.4;未报 seed) | 2–4 行 |
| [FADE](https://arxiv.org/abs/2607.01490) Power α | q^(α−1) | 7B 代码任务 α=2 pass@k 约 +5% | 3–5 行 |
| [CurveRL](https://arxiv.org/abs/2605.24331) | f_ref(p)/F_ref(p) | Qwen3-1.7B pass@1 16.9→17.1,pass@64 37.7→39.9(对 MaxRL) | 20–30 行 |
| [W-REINFORCE/NSR](https://arxiv.org/abs/2506.01347) | 正样本 ×λ(λ=0.1) | Qwen2.5-Math-7B MATH pass@1 76.3→76.6;pass@256 提升 | 2–3 行 |
| [Sign(b=0.5)](https://arxiv.org/abs/2605.07689) | 全错组也有梯度 | **MATH-500 G=8,3 seeds:29.3 vs DrGRPO 32.3**;Qwen3.5-2B 无增益 | 1–2 行 |
| [NGRPO](https://arxiv.org/abs/2509.18851) | 虚拟满分样本 | Qwen2.5-Math-7B MATH pass@1 76.17→76.73 | 5 行 |
| [f-GRPO](https://arxiv.org/abs/2602.05946) | 无闭式 w(p) | Qwen2.5-Math-1.5B LIMR 相对分 74.26→86.49,个别配置差于 GRPO | 30+ 行 |

- Lp 归一:未找到通用 Lp 组归一的论文。最接近的是 DGAE(L1)。可写成单参数族 D_s=(p q^s+q p^s)^(1/s),m=pq/D_s:s=2 为 GRPO,s=1 为 MAD,s→∞ 为 min(p,q) [推导]。
- Power-mean:[APMPO 2026](https://arxiv.org/abs/2605.04066) [摘要] 在算术和几何均值间插值(摘要未说明作用对象),不是 risk-seeking,Qwen2.5-3B-Instruct 上 +3.0。

### 1.2 为什么你们的 allocation 没有效果(数字均为 [推导])
1. **G=8 下 w(p) 只有 7 个自由度,且方案间差异小。** 用 Beta(0.295,0.513) 拟合"36% 全错、13% 全对"(只拟合两个矩,仅作量级参考),各方案的梯度质量分布如下:

| 方案 | m(K=1):m(4):m(7) | K≤2 | K=3–5 | K≥6 | p∈[.25,.75] 质量 |
|---|---|---|---|---|---|
| Dr.GRPO | .44:1:.44 | .30 | .49 | .22 | .59 |
| GRPO | .66:1:.66 | .34 | .42 | .24 | .55 |
| L1/MAD | 1:1:1 | .38 | .36 | .26 | .50 |
| RS β=2 | 1.02:1:.28 | .47 | .41 | .12 | .53 |
| MaxRL | 1.75:1:.25 | .57 | .34 | .09 | .47 |
| pass@4 | 2.34:1:.01 | .69 | .30 | .01 | .45 |
| GRPO×按 p(1−p) 抽样(假设你们的规则等效于此) | .29:1:.29 | .26 | .54 | .19 | .62 |

2. **选样和加权在期望上等价。** 抽样概率 π(p) 与权重 w(p) 的乘积才决定期望方向,所以 p(1−p) 和 history-posterior 已经是 w(p) 实验,且落在表中最偏中等难度的一端。
3. **零优势组梯度本来就是 0。** DAPO 动态采样不改变期望方向(混合组内部权重不变),只降方差。Adam 对全局缩放不变,所以 token-mean 分母变化也被抵消。噪声主导时 Adam 漂移约正比于 SNR,混合组 50.5%→70.4% 约 ×1.18,→100% 约 ×1.41,大致相当于把 200 步变成 236 或 282 步。**可用现有日志检验:若基线 step 142→200 的 greedy 增幅本身不到 1 pt,这些方法就不可能超过噪声。**
4. **收益主要来自与 prompt 无关的共享方向。** 单样本 RLVR 让 Qwen2.5-Math-1.5B 的 MATH500 从 36.0 到 73.6,与 1.2k 子集相当,其中非格式增益 8.6([Wang et al. 2025](https://arxiv.org/abs/2504.20571) [摘要]);随机奖励让 7B 提升 21.4,真实奖励 29.1([Spurious Rewards 2025](https://arxiv.org/abs/2506.10947) [摘要])。若梯度主要是共享分量,任何正权重都投影到同一方向。这是解释性假设,C0 可检验。
5. **"无提升"本身没有被证明。** 若每组 3 seeds、seed std=0.5,80% 功效的最小可检出差约 1.5 pt(5 seeds 1.0,8 seeds 0.75)。组均值 37.9–39.0 不能排除 +0.7 的真实效应。

### 1.3 w(p) 与 greedy / sampled 评测:未找到直接连接
- 查过的 w(p) 论文全部用采样评测:MaxRL(T=0.6)、NSR(T=0.6)、DGPO(T=0.6)、AsymGRPO(T=0.4)、FADE(T=1.0)、CurveRL、RS-GRPO、Barakat(32 样本)。多次定向检索均未找到把 w(p) 和 greedy 联系的工作;不能排除遗漏。
- 最接近的只是旁证:NSR 作者认为 greedy 准确率不可靠,把 pass@1 当作其近似 [原文];[DeepSeek-R1](https://arxiv.org/abs/2501.12948) 称 greedy 下重复率高、checkpoint 间波动大 [摘要];[DARE 2026](https://arxiv.org/abs/2605.09188) 用 T=0.6 rollout 加 greedy 评测,但没有分析两者关系 [原文]。
- [RLVR Sharpens the Pencil 2026](https://arxiv.org/abs/2611.02574) [原文]:OLMo-2 1B、GSM8K、200 题,greedy 比采样高约 3 pt,差值 +.030/+.035/+.075/+.020/−.005,无明显趋势。
- [Sparse but Critical 2026](https://arxiv.org/abs/2603.22446) [原文]:RL 改动集中在少量位置,高散度位置的 RL top-1 多在 base top-3 内,替换约 4–10% 的 token 就能恢复或抹去增益。但该文未测 greedy。
- MaxRL 猜测 GRPO 在高 p 处的权重上翘加剧 distribution sharpening,作者未验证 [原文]。[EM 2025](https://arxiv.org/abs/2505.20282) 也只是假设 EM 让 greedy 更有效 [原文]。
- **本报告的论证 [推导]**:greedy 对错是路径性质,不是 p 的函数,所以 **p 不是 greedy 目标的充分统计量**,任何 w(p) 都无法精确对准它。纯 sharpening 提高 p>0.5 题的采样 pass@1,但不翻转 argmax,对 greedy 贡献为零。此外 T=1 rollout 有相当部分在偏离 greedy 路径的状态上学习。

### 1.4 熵保持方法在此设置下
- **Clip-Higher 在这里是空操作 [推导]**:每步一次 Adam 更新即严格 on-policy,比率恒为 1,裁剪不触发(除非比率用 rollout 引擎 logprob)。MaxRL 对同样设置明确写明 clip 无效果 [原文]。所以 0.2/0.28 的设置不起作用。
- Forking token([80/20 2025](https://arxiv.org/abs/2506.01939) [原文]):32B +4.10,14B +2.99,**8B +0.53**,作者称增益随规模增大;无更小模型结果。
- KL-Cov/Clip-Cov([Cui et al. 2025](https://arxiv.org/abs/2505.22617)):7B 均值 38.6→40.6,verl 已内置 `loss_mode`;数字只核到 [verl recipe 页](https://verl.readthedocs.io/en/v0.5.x/algo/entropy.html)和 README,未读 PDF。
- 训练仅 200×128/10.6k≈2.4 epoch。[Overtraining 2026](https://arxiv.org/abs/2606.15455) [原文] 在 7B 上见到 pass@1 约 5 epoch 后才平台,所以"熵塌缩导致过训练"在这里未必成立,先看熵日志。
- [ScaleRL 2025](https://arxiv.org/abs/2510.13786) [原文]:prompt/batch/无归一三者接近;但去除零方差 prompt 和 prompt-average 聚合的渐近线更高(文本无数值,算力规模远大于此)。这与第 1.2 节第 3 点并非同一 regime,不能直接外推。

## 2. Candidate ideas(GPU 成本以"1 run=一次基线"计)

**C0. 桶级翻转审计与梯度对齐(先做,其他方案的前提)**
- 做法:(a) 对 base 和基线终点 checkpoint,在验证集上跑 greedy 和 32 样本 T=1,统计"greedy 翻转率 × 初始 p 桶";(b) 在训练集留出切片上算各 K 桶梯度 g_K,以及留出集 greedy 错题的代理梯度 g_val,看 cos(g_K, g_all) 和 ⟨g_val, g_K⟩(即 Barakat 的 agreement score)。
- 为什么有效:直接判定翻转是否集中在 p∈[.25,.75](第 1.2 节表的前提)、共享方向假设是否成立,并给出经验最优桶权重。
- 工作量 6–10 小时,约 0.2 run。风险低。需要:base 和终点 checkpoint、基线日志、逐题 greedy 结果。不得用验证集调权重。

**C1. Greedy 感知权重 w(p, g)(首选,文献空白)**
- 做法:每步对 128 个 prompt 加一次 T=0 生成(生成量约 +12.5%,不进 loss),得到 g∈{0,1},按 (g,K) 查表加权。初值:g=0 且 K≥6 ×3;g=0 且 K=1–5 ×2;g=1 且 K≤4 ×1.5;g=1 且 K≥6 ×0.25。再归一到均值 1。最终表用 C0 的结果替换。变体:把错误的 greedy 回答作为额外负样本,只在高熵 token 上生效(直接压低错误的 argmax)。
- 为什么有效:p 不是 greedy 的充分统计量,g 才是缺失变量;它把梯度从"已 greedy 正确"的 sharpening 挪到可翻转的题上,这是 allocation 规则做不到的。
- 工作量 8–12 小时(约 30–50 行),≥5 seeds。风险中高。需要:vLLM 第二组采样参数;对照组用打乱 g 的同分布权重,以排除"只是重新加权"。主观预期 0–1.5 pt [估计]。

**C2. 一行优势函数对照:AsymGRPO(.9,.4) 与 MaxRL**
- 为什么有效:AsymGRPO 是唯一在同一模型上报告 pass@1 增益的(+2.27,但无 seed、T=0.4、多次更新、lr 2e-6)。MaxRL 是 hard 一侧的干净代表。预期 pass@k 上升,greedy ±0.5 [估计],即使为负也能补全"为什么"这个故事。
- 工作量 2 小时,2 arm×5 seeds。风险:工程低,结果为零的概率高。注意 K=1 时 A₊=7^0.9≈5.8,需上限裁剪 [推导]。需要:同时报告验证集 mean@16 和 pass@16。

**C3. 只在高熵 token 上更新(top-20%)**
- 为什么有效:argmax 翻转只可能发生在 top-1 margin 小的位置 [推导],而 Adam 的更新预算有限,集中到这些位置能提升相关方向的 SNR。
- 工作量 2–3 小时(5–10 行),3–5 seeds。风险中:1.5B 未测过,8B 已基本无增益。与 C1 正交,可叠加。

**C4. 降低 rollout 温度(T=0.7–0.8,需确认规则允许)**
- 为什么有效:让采样状态更靠近 greedy 路径,是 C1 变体的最便宜近似 [推导]。DARE 用 T=0.6 rollout 加 greedy 评测,但无单独消融。
- 工作量 1 小时,3–5 seeds。风险中:[ESRL 2026](https://arxiv.org/abs/2609.13058) [摘要] 在 MoE 上观察到 T 从 0.6 升到 1.0 时性能提升,方向相反。需要:确保训练端 logprob 用同一温度。

**C5. 全错组小幅负信号(ε=0.05–0.1,仅当 C0 显示全错桶与 g_val 正对齐时才做)**
- 为什么有效:36% 的组目前没有任何信号。但证据混杂:NGRPO +0.56,Sign 在 G=8 MATH-500 反而 −3.0。
- 工作量 2 小时。风险高。需要:token 长度上限,全错回答通常较长,会在 token-mean 下放大。

**C6. 增大有效步长(超出本角度,需确认 lr 和步数是否可改)**
- 为什么有效:Adam 使 w(p) 无法增加步长,每参数总位移上界 200×1e-6=2e-4 [推导]。lr 2e-6(AsymGRPO)和 4e-6(Pass@k Training 消融)均有先例。工作量 0.5 小时。风险中。

**不建议**:PKPO 退火(原文在 step 1500 才切换,200 步来不及);Pass@k Training(N=32,7B 起);调 Clip-Higher(空操作);Dr.GRPO 只作对照(与 GRPO 的 flip 区质量差约 4 pt)。

## 3. Pitfalls 与已知负面结果
- **Pass@k 伤 pass@1**:Barakat 证明在"负干扰 prompt 更难"的分离假设下,k 超过阈值时梯度必然冲突,1.5B 上实测 −2.40;PKPO 上 Gemma2-9B MATH pass@1 22.24→20.69(k=8),Llama3.1-8B 51.15→48.63。[Pass@k Training](https://arxiv.org/abs/2508.10751) 的 32B pass@1 也略低(44.5 vs 45.2)。
- **RS-GRPO**:1.5B pass@1 持平;附录 A 的 β 衰减、切回均值奖励、难度自适应 β 都没有超过固定 β=2;在简单题上偶尔出错。
- **FADE**:失败偏向权重学得快,但权重更新塌缩到 rank-1,pass@100 和 AIME 下降;pass@k 式权重把预算耗在不可解题上;大 α 缩小有效样本量。
- **MaxRL**:GSM8K 上初期 pass@1 慢于 RLOO/GRPO;附录图 16 也注明 pass@1 先落后 GRPO、后期才反超(未确认对应哪个设置),而这里只有 200 步(其 Qwen3 实验为 1000 步)。
- **BBG**([Overtraining 2026](https://arxiv.org/abs/2606.15455)):门控会降低 pass@1。[Reasoning Boundary Paradox 2025](https://arxiv.org/abs/2510.02230) [摘要] 同样主攻 pass@k。
- **报告增益不可比**:AsymGRPO、DGPO 未报 seed,评测都是采样,AIME 题少;DGPO 的 +4.45 中 MQR 数据改写贡献 +3.05,算法只有 +1.32。
- **token-mean 会改写 w(p)**:实际权重 ∝ Σ|A_i|·L_i,长的错误回答占更多份额,所以序列级 m(p) 只是近似。应记录各桶的 token 份额。
- **评测噪声**:500 题上 38% 的二项 SE 约 2.2 pt,1 pt 只相当于净 5 题。组间比较用逐题配对(McNemar)。mean@16 噪声更低,可作次要指标,但不能替代 greedy。
- **不要用验证集拟合 C0/C1 的权重表**,否则结果无效。
- **第 1.2 节的 Beta 拟合只有两个矩约束**;flip 区 [.25,.75] 是未验证假设,C0 之前不应写进论文。

## 4. 未能核实
- [HA-DW 2026](https://arxiv.org/abs/2601.08521):只见检索片段(MATH500 难题 +3.4%,G=8 胜过 G=16),未读正文。
- [Rewarding the Unlikely 2025](https://arxiv.org/abs/2506.02355):只见摘要,结论来自定理证明任务。
- MaxRL 的 Qwen3 pass@1 具体数字在图中,无法读取;16.1→16.9 取自 CurveRL 复现。
- DARO、BNPO 未检索到,未纳入。
