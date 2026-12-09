# 1B:为 p≈0 prompt 注入新学习信号(文献调研,截至 2026-11-07)

核验标记:**[正文]** 经 WebFetch 从论文 HTML 抽取到表格或数字(由抽取模型转述,未逐字人工核对);**[摘要]** 只看了摘要或页面摘要;**[片段]** 只见搜索片段或第三方总结,未核实。文中 "推断" 是我的推理,不是论文结论。

## 结论先行
- 我核到的、在 **Qwen2.5-Math-1.5B 本体**上有数字的方法只有 6 个:Scaf-GRPO、LUFFY、HPT、ReLIFT、GRPO-VPS、ExGRPO。它们报告 +2 到 +8 分,但**都没有多 seed 的匹配算力对比**,训练步数也都比 200 步多或未写明。
- 这些增益的可复现性差:同一方法换作者重跑常缩到噪声内(见下)。对本任务的合理先验是 +1 到 +3 分,不是论文标题的 +8 分。
- 最值得先试的两条:(1) 只在全错组上用**参考答案似然**做回退奖励,零外部数据,覆盖 DAPO;(2) Scaf 式**分层提示**,唯一在同一 base 上有 greedy 增益的 hint 方法。在这之前先跑 D0 诊断,它决定 "新信息" 这条路是否成立。

## Key findings

### 方法对照表(增益均为作者报告,除非注明)
| 方法 | 新信号来源 | 报告增益 | 模型 | Math-1.5B? | 开销 | 匹配算力? |
|---|---|---|---|---|---|---|
| [Scaf-GRPO 2025](https://arxiv.org/abs/2510.19807) [正文] | R1 看标准解写 3 级 hint;hint 成功轨迹替换 1 条失败轨迹 | greedy 37.6→41.5,avg@16 36.5→39.8;7B 45.2→50.9 | Math-1.5B/7B | **是** | 7B 触发 17.4%;到最佳 ckpt 12h vs 13h | 否;未报 seed |
| [OC-GRPO 2026](https://arxiv.org/abs/2607.19313) [正文] | **MATH L3-5 人写解前缀**,ratio 对无提示 prompt 做 IS 校正 | P@1 17.6→19.4(1 seed);7B 27.8→31.7(3 seeds) | Qwen2.5-Instruct 1.5/3/7B | 否(Instruct) | 称可忽略,未量化 | 同 D_aug 比基线;无 FLOPs |
| [POPE 2026](https://arxiv.org/abs/2601.18779) [正文] | oracle 短前缀,1:1 混无提示版,不模仿 | AIME25 49.6→53.1,HMMT 31.0→37.8 | Qwen3-4B-Inst | 否 | 未报 | 否 |
| [QuestA 2025](https://arxiv.org/abs/2507.13266) [正文] | R1 解的前 50%→25% 拼进题目 | 消融 60.44→63.26(2K 步) | Nemotron-1.5B(蒸馏) | 否 | 未报 | 否 |
| [SEELE 2025](https://arxiv.org/abs/2509.06923) [正文] | V3 解,按 3PL 模型调 hint 长度至 50% | 24.2→34.2(LUFFY 25.8) | Qwen2.5-1.5B base,400 步 | 否 | 同为 32 rollouts/步 | rollout 数相同 |
| [AdaPrefix 2026](https://huggingface.co/papers/2607.07674) [正文] | R1 前缀,闭环控制 k/G≈0.5,退火到 0 | Qwen3-1.7B 1.6×,0.6B 2.1× | Qwen3 0.6-4B | 否 | 预处理不计入;代码未开源 | 作者称匹配 FLOPs |
| [SAGE 2026](https://arxiv.org/abs/2602.03143) [正文] | 策略自写 plan(看 R1 解),崩塌时才启用 | +1.2~+2.0 | 3B/4B/7B | 否 | 2.3×;light 版 1.2× | 否 |
| [HiLL 2026](https://arxiv.org/abs/2604.00698) [正文] | 联训 hinter,奖励低 hint 依赖 | 7B 41.1→44.2;3B 21.9→24.6 | Llama-3B/Qwen-7B | 否 | 每步 2.6-3.8× | 否 |
| [NuRL 2025](https://arxiv.org/abs/2509.25666) [正文] | 自生成抽象提示,GRPO 收敛后才用 | +0.79~+1.75 | 3-4B | 否 | 8+8 ≤ GRPO 的 16 | **基本是**(同步数、rollout 更少) |
| [LUFFY 2025](https://arxiv.org/abs/2504.14945) [正文] | 组内 1 条 R1 轨迹 + 7 条 on-policy,policy shaping | 30.0→38.0(500 步) | Math-1.5B/7B 等 | **是** | SAGE 测 1.2× | 部分(7B) |
| [HPT 2025](https://arxiv.org/abs/2509.04419) [正文] | 全错时改用 SFT 损失(γ=0) | 34.0→41.9;γ=1/8 反降到 38.7 | Math-1.5B/7B | **是** | 未抽到 | 否 |
| [ReLIFT 2025](https://arxiv.org/abs/2506.07527) [正文] | 缓存最难题,攒够做一步 SFT(用 ~19% 示范) | 34.2→36.5;7B 52.6 | Math-1.5B/7B 等 | **是** | 52 vs 40(×8 GPU-h) | 否(RL 600 步用 40h,未对齐 52h) |
| [SFT→RL 2026](https://arxiv.org/abs/2604.23747) [正文] | 修 bug 后的朴素 SFT 再 RL | 7B ID 57.0,胜混合法 3.8 | Math-7B/Llama-8B | 否 | 50 步版 3.63e19 vs LUFFY 6.65e19 FLOPs | **是** |
| [GRPO-VPS 2026](https://arxiv.org/abs/2604.20659) [正文] | 段落边界探测 P(y\*\|x,z≤k),用增量作过程奖励 | 41.0→43.6(AIME24 反降 18.3→15.0),长度 −11% | Math-1.5B/7B | **是** | +前向;未量化 | 否;训练 seed 未说明 |
| [RLPR 2025](https://arxiv.org/abs/2506.18254) [正文] | 参考答案平均 token 概率,减无推理基线 | MATH-500 76.5→78.0,AIME24 17.7→16.3 | Qwen2.5-7B 等 | 否 | 称单次前向 | 否 |
| [MIG 2026](https://arxiv.org/abs/2602.01034) [摘要] | 每步答案似然的边际增益 | 单次对比全胜 GRPO | 未抽到 | 未知 | - | 否 |
| [ExPO 2025](https://arxiv.org/abs/2507.02834) [正文] | 看答案自写解释当正样本 | L5 pass@4:23% vs 专家 SFT 12% vs GRPO 2% | Qwen2.5-3B-Inst | 否 | 未量化 | 否 |
| [SCRL 2026](https://arxiv.org/abs/2605.22074) [正文] | 外部 LLM 把解改写成 K=4 可验证子题 | Qwen3-4B +4.1,14B +1.9 | 3-14B | 否 | 响应长 1.5× | 否 |
| [ExGRPO 2025](https://arxiv.org/abs/2510.02245) [正文] | 回放自身成功轨迹(不是新信息) | Math-1.5B ID +5.3 | Math-1.5B/7B | **是** | 未抽到 | 否;全错题进不了 buffer |

### 跨论文要点
- **第三方重跑时增益缩水。** Scaf-GRPO 在 SAGE/HiLL 的复现里约等于 GRPO(Llama-3B 21.5 vs 21.9,Qwen-7B 41.0 vs 41.1,hint 改用 GPT-5.2)。LUFFY 在 Math-1.5B 上自报 38.0 vs 30.0,但 HPT 重跑 34.7 vs 34.0;SEELE 里 25.8 vs 24.2(Qwen2.5-1.5B base);SAGE 里在 Llama/Qwen3 上低于 base。POPE 称 LUFFY 在硬题上无法稳定训练。
- **混合式方法的基线有问题。** 2604.23747 指出 DeepSpeed CPU-offload 优化器和 OpenRLHF 损失聚合两个 bug 压低了 SFT 基线。修复后 SFT→RL 胜所有混合法,但 OOD 上 SRFT 仍更高(62.5 vs 59.9)。[Unified View(HPT)](https://arxiv.org/abs/2509.04419) 的 1.5B 数字发表更早,要按此打折。
- **1.5B 上硬前缀不灵。** OC-GRPO 用同一 D_aug 复现基线:1.5B 上 PrefixRL −7.2%、BREAD −0.7%、POPE +1.7%(1 seed),且 OC-GRPO-Fixed 的 P@16 还略低于 GRPO(38.5 vs 39.0)。作者归因于小模型吸收不了 "带前缀训练、无前缀部署" 的错配。去掉 IS 校正会 reward collapse。
- **hint 产生信号不等于迁移到无提示策略。** HiLL 证明 p ≥ p_h·exp(−ρ_c),不约束时 hint 依赖度持续上升。NuRL 发现抽象提示最好、给答案严重伤害泛化。SAGE 中 logprob 去掉 hint 后从 59.2 降到 56.5,这与 OC-GRPO 看似相反,差别可能在是否做完整 IS 校正(推断)。
- **时机很重要。** Scaf-GRPO 1.5B 上无 exemption 期 38.7 vs 41.5;NuRL 从头加 hint 也变差。
- **自蒸馏在小模型上弱。** SDPO [正文]([2601.20802](https://arxiv.org/abs/2601.20802))在 Qwen2.5-1.5B-Instruct 上不如 GRPO,7-8B 才持平或更好。RLSD [正文]([2604.03128](https://arxiv.org/abs/2604.03128))只有 8B VLM 数据,GRPO 53.86 / OPSD 52.49 / RLSD 56.18,且 OPSD 在 10-20 步后下滑。[2609.20612](https://huggingface.co/papers/2609.20612) [正文] 发现 Qwen3-1.7B 上增益多数不需要参考解。[2608.25936](https://arxiv.org/abs/2608.25936) [正文] 指出 OPSD 头条数字取最佳 ckpt,Qwen3-8B 上 pass@16 由 83.6 降到 78.5。
- **PRM 不是捷径。** GRPO-VPS 表中 GRPO+Skywork-1.5B PRM 40.7 < GRPO 41.0。[PURE 2025](https://arxiv.org/abs/2504.15275) [摘要] 列出 PRM 三种 hacking,min-form 才达到与 RLVR 相当。[uPRM 2026](https://arxiv.org/abs/2605.10158) 片段称 Math-1.5B 上 +4 分、监督 PRM 数百步后崩溃 [片段,1.5B 数字未核实]。
- **唯一的严格同预算多臂研究**([Hints, Critics, Teachers 2026](https://arxiv.org/abs/2608.21811) [正文],Qwen2-VL-2B,500 步,lr 1e-6,但单 seed):hint 探索在硬切片 +~10;hint token 上加 UFT 式似然损失没有额外收益;只在失败时蒸馏等于 GRPO;hint+蒸馏不叠加;留出 "通用" 切片与真实迁移排序相反(ρ=−0.74)。
- **未搜到**的内容:Qwen2.5-Math-1.5B、200 步、≥3 seed、匹配 token 的 hint 或混合对比;以及 "只在全错组用答案似然回退" 的已发表方法(相邻工作是 [NGRPO 2509.18851](https://arxiv.org/abs/2509.18851)、[RL-ZVP 2509.21880](https://arxiv.org/abs/2509.21880),均只看片段)。[Hint-RLVR 综述](https://www.preprints.org/manuscript/202606.1050) 页面 403,未读。

### 为什么这对本任务重要(推断,非文献结论)
- **"G=8 全错" 不等于 p≈0。** p=0.05 时全错概率 66%。36% 全错组里有多少真不可解,目前没有测量。OC-GRPO 中 5,586 道 MATH L3-5 只有 595 道 64 次全错(7B 模型)。
- **MATH 解可能覆盖错了一半。** 5,586 这个数说明 10.6k 里约 5k 是 DAPO(待核对)。全错题很可能集中在 DAPO,而它只有答案。[Qwen2.5-Math 报告](https://arxiv.org/abs/2409.12122) [正文] 称 Instruct 的 SFT 数据取自 MATH 训练集;base 是否见过未写明,但 MATH 解对这个家族未必算新信息。
- **greedy 是阈值指标。** 把硬题 p 从 0 推到 0.1,greedy 分几乎不变;只有 p≈0.3-0.7 的题翻转才加分。所有 "救硬题" 方法都得靠向中等题的迁移才能在这个指标上显现。
- **200 步太短。** Adam 更新量与梯度尺度基本无关,每坐标累计位移上限约 200×1e-6=2e-4,砍零优势组不增加步长,这或许也是重分配无效的原因之一。对比文献:LUFFY/SAGE 500 步,POPE 1000 步(batch 32),QuestA 2000 步(lr 2e-5),[KnowRL](https://arxiv.org/abs/2604.12627) 2960 步,SFT→RL 的 SFT 阶段 lr 5e-5。文献结果不能直接外推到这个预算。

## Candidate ideas(预算:工程小时 + 基线 run 次数;先验是我的主观判断)

**D0. 可解性与指标诊断(必须先做)**
- 想法:冻结 step-200 ckpt,对末期全错 prompt 抽样约 500 道,测 pass@64/128,按 DAPO/MATH 分层;对 MATH 部分扫前缀 0.2/0.4/0.6/0.8;验证集报 mean@16 和按 p 分箱的逐题翻转表。
- 为何:决定问题是 "采不到" 还是 "不会"。若 pass@128 大多 >0,新信息不是瓶颈;若全错题 >70% 来自 DAPO,MATH 前缀路线封顶。
- 工作量:4h,低于 1 次 run。风险:低。需要:现有 ckpt 和推理脚本。

**C1. 全错组答案似然回退奖励(GRPO-VPS/RLPR 的窄化版,未见已发表)**
- 想法:仅对全错组,算每条轨迹截断后追加答案模板的 P(y\*|x,z),减去无推理基线,组内标准化后乘小系数 α(从 0.1 起)作为优势。非全错组保持 ±1 不变。
- 为何:这是唯一把 DAPO 的答案本身变成梯度、又不需要解或教师的方案,且不生成额外 token。同 base 的 GRPO-VPS 有 +2.6 分(无 seed 信息,训练集是 MATH 而非 DAPO)。
- 工作量:6-8h + 3 次 run。风险:中。需要:一次额外前向,α 小扫描;监控答案似然与真实 pass 率的相关性。
- 主要风险:DAPO 是整数答案,先验高,必须去偏(RLPR 去偏消融 −2.5);序列似然未处理时差约 22 分。先离线验证:在已有 rollout 上,该分数能否区分 "后来解出" 与 "从未解出" 的题。

**C2. Scaf-lite:分层 hint,接在 history-posterior 选择器之后**
- 想法:用强教师离线为低后验题写 3 级 hint(知识/计划/解法)。DAPO 无解时让教师看答案写,并验证能解到 y\*。前 15%(约 30 步)不启用;之后用已有后验把低 p 题直接路由到带 hint 的 rollout,hint 成功轨迹替换 1 条失败轨迹;逐级加深。
- 为何:我查到的唯一有同 base greedy 增益的 hint 方法。复用已有选择器,不用先探测再重采,token 接近持平;事后重采的话约 +36% rollout(46 组×8)。
- 工作量:10h + 教师生成 + 3 次 run。风险:中。需要:教师模型(是否允许外部教师请确认);需把 ratio 处理对齐到 C3 以便消融。
- 注意:第三方复现约等于 GRPO,这是该路线最大的不确定性。

**C3. OC-GRPO 式 IS 校正前缀,只用 MATH 人写解**
- 想法:硬 MATH 题用最短可解前缀采样,ratio 用 π_θ(y|x)/π_old(y|g(x))。对比无校正版本(POPE 式)。
- 为何:数据(MATH L3-5)与本任务完全一致,且 IS 校正直接针对 1.5B 上观察到的错配;改动小。
- 工作量:6h + 3 次 run。风险:中高。需要:MATH 解分句,预计算每题前缀级别。
- 上限:受 D0 中 MATH 硬题占比约束;1.5B 证据只有单 seed 且 P@16 未升。比值无裁剪时方差要监控(论文未说明 γ 是否裁剪)。

**C4. 答案条件自举前缀(ExPO + 前缀,无外部教师,未测试的组合)**
- 想法:让当前策略看 (题, y\*) 写解答,截取前 30-50%,在**不给答案**的上下文下续写;只保留续写 p>0 的前缀,作为 DAPO 题的自制 hint。
- 为何:绕开 DAPO 没有解的问题,且前缀在策略分布内(ExPO 显示自解释优于专家 CoT)。续写验证能滤掉 "凑答案" 的伪推理。
- 工作量:8h + 1 次离线生成 + 2 次 run。风险:高。需要:D0 证明 DAPO 全错题不是几乎全部无解;1.5B 的 rationalization 质量未知。

**C5. HPT 门控 SFT(全错组用示范损失)**
- 想法:全错组把 RL 损失换成示范轨迹 SFT 损失,γ=0。示范用 Math-7B-Instruct 拒绝采样(短 CoT,放得进 4K),不用人写解。
- 为何:零额外 rollout,1.5B 上报告增益最大。
- 工作量:6h + 3 次 run。风险:中高。需要:示范集;确认 SFT 损失是否算在 200 步协议内。
- 注意:ReLIFT 每步交替版崩到 23.8;HPT 增益依赖 R1 长 CoT 和可能偏低的基线;lr 1e-6 下 SFT 能否生效未知。

**C6. SFT→RL 上界对照(协议外)**
- 想法:若允许额外 SFT 阶段,用拒绝采样数据短 SFT,再跑相同 200 步 RL,按总 FLOPs 比。
- 为何:2604.23747 是匹配算力下最强证据,可以告诉你 "新信息" 的实际上界。
- 工作量:4h + 1.5 次 run。风险:低(作为对照)。需要:协议例外;先核对 SFT 框架没有上述 bug。

不建议在此预算下做:SCRL(需外部生成器和解,对 DAPO 不适用)、HiLL(每步 2.6-3.8×)、SDPO/OPSD 单独使用(1.5B 证据为负)、PRM 奖励。

**优先级:** D0 → C1 与 C2 并行 → 按 D0 选 C3 或 C4。预期(主观):C1、C2 各约 35% 概率达到 ≥+1.5 分;C3 约 25%;全部无效也是合理结果,且结合 D0 能解释为 "200 步 + greedy 下瓶颈不在硬题信号"。

## Pitfalls and known negative results
- **比较必须匹配 token 与 seed。** 基线 ±0.5,组均值范围 37.9-39.0,要 ≥3 seed、固定 200 步、报总生成 token,并做逐题配对检验(McNemar);500 题单次二项 SE 约 2.2 分。C2/C3 需加对照:GRPO 把 G 调到等 token,以及**随机/无关 hint**([2609.20612](https://huggingface.co/papers/2609.20612) 显示换成别题参考约 −2 分,可作为校准)。
- **不要取最佳 ckpt。** SAGE/Scaf-GRPO 等报告最佳 ckpt;OPSD 的 AIME25 43.9 vs 终点 41.1。固定用 step-200。
- **同时报 greedy、mean@16、pass@16 与按难度分箱。** 这类方法的增益可能只出现在 pass@k;反之 pass@k 也可能下降(OC-GRPO 1.5B、OPSD)。
- **Qwen2.5-Math 的信号本身可疑。** [Spurious Rewards 2025](https://arxiv.org/abs/2506.10947) [摘要]:7B 上随机奖励 MATH-500 +21.4(真奖励 +29.1),其他家族不成立。[Reasoning or Memorization 2025](https://arxiv.org/abs/2507.10532) [片段]:MATH-500 有污染迹象。所以 "加了 X 涨分" 可能只是格式或引出效应,需要随机信号对照;也要确认验证集与 MATH 解/hint 无重叠。
- **4K 上下文限制。** Qwen2.5-Math 按 4K 预训练;LUFFY 改 rope theta 到 40000、窗口到 16K 才能放 R1 轨迹。R1 长 CoT 类方法不能直接照搬,且 hint/前缀会挤占响应长度。
- **风格错配。** 全 oracle SFT 严重伤害 Qwen3-4B(POPE,AIME25:纯 RL 49.6 vs SFT+RL 33.9);1.5B/NuminaMath 上 SFT+GRPO 0.242 < GRPO 0.347(BREAD,不是 Math 模型)。SFT 还拉长输出。
- **naive 混合的熵塌缩。** LUFFY 称未 shaping 的混合收敛快但熵迅速塌缩、提前平台化。
- **探索奖励不是替代。** POPE:熵奖励、提高 clip、优化 pass@k 都未提升可解性。
- **rollout 放大不是免费对照。** [DARS 2025](https://arxiv.org/abs/2508.13755) [正文]称 Qwen2.5-Math-1.5B 上朴素加 rollout 可能伤 Pass@K;[BroRL](https://arxiv.org/abs/2510.01180) [片段]结论相反,未见对照实验。
- **ray interference。** POPE:混入无 hint 易题使硬集 pass@1 13.55→8.22;本任务的混合数据同样可能如此。
- **答案似然的失败模式。** 原始序列似然远差;RLPR 在 AIME24 输给规则奖励;过程奖励可能让模型提早 "猜答案",要监控长度和答案提前出现率。
- **教师泄漏。** 让 hint 包含答案会伤害泛化(NuRL);RLSD 观察到 OPSD 模型引用它没见过的参考解。hint 生成后要做答案字符串过滤。
- **DAPO 没有解。** 我未找到把 DAPO-Math-17k 对齐到 NuminaMath/OpenR1 解的来源,来源关系未确认;POPE 的 DAPO 例子用的是 Gemini-2.5-Pro 生成解,不是人写。
