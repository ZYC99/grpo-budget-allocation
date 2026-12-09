# A1 研究计划：GRPO 中 rollout 预算分配的收益从哪里来？

> 路线：A 算法创新型 ｜ 中期答辩：2026-11-09 ｜ 服务器：pro5k `/home/tione/notebook/rlvr_alloc`

## 1. 背景与基线不足

- GRPO 每道题固定采 G 条回答；全对/全错的组优势为 0，梯度白算。ThinkPrior 统计均匀采样约 39% rollout 落在零优势组。
- 2025–2026 已有大量"自适应分配"方法：DAPO 动态采样（过采样+过滤）、GRESO（预测跳过）、Online Difficulty Filtering（方差下界，EACL'26）、Pilot-Commit（按 p(1−p) 分配）、HORA（Beta 后验 + hit-utility）、MoPPS / SEC / DUMP（bandit 课程）、VSR（对重置状态做 Neyman 分配）。
- **未被回答的问题**：这些方法在 verl/DAPO 常用的 token-mean / sample-mean 损失聚合下，一道题采 n_q 条 ⇒ 它在批梯度里的权重 ∝ n_q。也就是说，**"再分配"同时隐式地做了"重加权"**。现有论文把收益归因于"采样更有效"，但没有把两者拆开：
  - (a) 隐式重加权：改变了不同难度题目的期望梯度权重（类似 Dr.GRPO vs GRPO 的 √(p(1−p)) vs p(1−p) 权重差异，见 2607.00152）；
  - (b) 方差削减：同样的期望权重下，多采样降低该题梯度估计的方差。
- 若收益主要来自 (a)，那么**零额外采样**的重加权就能拿到同样效果；若来自 (b)，则应按方差最优原则（Neyman 分配）去分配。

## 2. 可检验假设

- **H1（解耦）**：在算力（生成 token 数）匹配下，自适应分配相对均匀 GRPO 的提升，有显著部分可由"仅重加权"复现。
  - 判据：`Reweight-only` 恢复 `Alloc` 相对 `GRPO` 增益的比例 ρ = (Acc_RW − Acc_GRPO)/(Acc_Alloc − Acc_GRPO)。ρ ≥ 0.5 支持 H1；ρ ≈ 0 则否定，收益来自方差削减。
- **H2（Neyman 分配）**：把"权重"和"采样数"解耦——先由估计器确定目标权重 w_q，再按 n_q ∝ w_q·σ_q 分配（σ_q 为该题梯度估计标准差的代理，≈√(p̂(1−p̂))），在同 token 预算下，比 p(1−p) 启发式分配有更高的准确率 / 每 token 效率。
- **H3（估计器匹配）**：最优分配规则依赖优势归一化方式（GRPO-std 的权重 ∝ √(p(1−p))，Dr.GRPO ∝ p(1−p)）；不匹配的组合会出现"重复计权"，表现为对极端难度题目过度/不足关注。

## 3. 技术方案

统一记号：批内题目 q，后验成功率 p̂_q（Beta(α,β)，跨 epoch 带折扣更新），总预算 N = B·Ḡ 条 rollout。

```
for step:
    Q = sample_prompts(B)
    pilot: 每题采 g0 条 (如 4) → 更新 p̂_q, σ̂_q
    # 规则 R ∈ {uniform, DS, p(1-p), Neyman}
    n_q = allocate(R, p̂, σ̂, budget = N - B*g0)
    采剩余 rollouts → 组内优势 A_{q,i}（GRPO-std 或 Dr.GRPO）
    # 权重控制 C ∈ {implicit, corrected, reweight-only}
    implicit:      loss = Σ_q Σ_i ℓ_{q,i} / Σ_q n_q        # 默认，权重 ∝ n_q
    corrected:     loss = (1/T) Σ_q (c/n_q) Σ_i ℓ_{q,i}    # 只抵消 n_q 倍数，权重与均匀采样（G0）一致，只保留方差削减
    reweight-only: n_q ≡ Ḡ, loss = Σ_q w_q Σ_i ℓ_{q,i}/Ḡ, w_q = n_q^R/Ḡ  # 只重加权，不改采样
    update θ
```

实现基于 verl 0.9.1（DAPO recipe 的 dynamic-sampling 循环处插入 allocate 与损失聚合）。

## 4. 验证计划

| 组别 | 采样 | 损失权重 | 作用 |
|---|---|---|---|
| G0 GRPO | 均匀 Ḡ=8 | 均匀 | 基线 |
| G1 DAPO-DS | 过采样+过滤 | implicit | 强基线（注意其额外生成量需计入预算） |
| G2 Alloc-p(1−p) | pilot+p(1−p) | implicit | 复现 Pilot-Commit 类方法 |
| G3 Alloc-corrected | 同 G2 | corrected | 只剩方差削减 → 检验 H1 |
| G4 Reweight-only | 均匀 | w_q 来自 G2 规则 | 只剩重加权 → 检验 H1 |
| G5 Neyman | pilot+n∝wσ | corrected | H2 |
| G6 = G2/G5 × Dr.GRPO | | | H3（估计器交叉） |

- 模型：Qwen2.5-Math-1.5B（GRESO 等同规模工作通用）；时间允许加 Qwen3-1.7B-Base 做第二家族。
- 数据：DAPO-Math-17k 训练；评测 MATH500、AIME24/25（avg@16）、AMC23。
- 数据划分（课件 P12"先划分训练、验证、测试，再调参和分析"）：从 DAPO-Math-17k 去重后**留出 500 题作验证集**，只用它做超参选择和 checkpoint 选择；MATH500 / AIME24/25 / AMC23 只作测试集，只在固定 checkpoint 上评一次。
- 指标：准确率 vs **累计生成 token 数**（主图）、pass@1 / pass@16、零优势组比例、各难度桶的梯度份额、训练熵。
- **覆盖分析**（课件 P9 必要验证项）：训练集中有多少题至少获得过一次非零梯度、困难题是否被"饿死"、各难度桶的采样份额随训练的变化。
- 公平性：所有组按生成 token 数对齐比较，**另报墙钟时间与显存**（课件 P12）；每组 **3 个随机种子**，报告均值 ± 标准差并说明误差条含义；评测脚本与解码参数固定，不在测试集上调参。
- 预算（待冒烟测试校准）：单 run ≈ 2 卡 × 0.5–1 天。优先保证 H1 核心四组 G0/G2/G3/G4 × 3 种子 = 12 run；G1/G5/G6 视剩余算力补齐。

## 5. 预期产出

1. 统一框架下的分配方法公平对比（算力匹配）；
2. "再分配 = 重加权 + 方差削减"的解耦实验与结论（无论 H1 成立与否都是有效结论）；
3. Neyman 分配方法及其与优势归一化的匹配规则；
4. 代码与可复现实验日志。

## 6. 可行性、风险与降级

| 风险 | 降级方案 |
|---|---|
| 1.5B 上各组差异小于种子方差 | 改用更难的子集、拉长训练；或缩小到 Qwen2.5-0.5B 增加种子数 |
| pro5k 共享卡被占（现约 3–5 张空闲） | 单 run 改 1 卡 + 减小 batch；优先跑 G0/G2/G3/G4（H1 核心四组） |
| verl 在 Blackwell/CUDA13 上装不上 | 退回 TRL GRPOTrainer + vLLM colocate，自写分配循环 |
| H2 不成立 | H1 解耦结论单独成文，仍是完整贡献 |

## 6.5 课程要求对照（《强化学习大作业》课件）

| 课件要求 | 本计划对应 |
|---|---|
| P9：GRPO 策略优化 · 采样分配 · 固定生成预算、消融、覆盖分析 | 选题本身；§4 token 对齐、G0–G6 消融、覆盖分析 |
| P12：基线 = 原算法 + 最接近方法，同一评测协议 | GRPO + DAPO-DS + Pilot-Commit 类分配，统一 verl 评测 |
| P12：≥3 种子；预算匹配并报时间显存；先划分数据再调参 | §4 已补 |
| P25：最终提交 PPT + 贡献与 AI 使用声明；正文 4–6 页（NeurIPS 2026 模板）；代码/配置/日志/数据说明；命令可复核 | 每个实验目录保留 config、命令、日志；README 写复现命令 |
| P29：标注代码来源与自主改动；核验 AI 生成的代码、实验与解释 | 基于 verl 0.9.1，自主改动单独成 patch 并在 CHANGES.md 中记录 |
| P30：第 3–4 周方法实现与关键消融，第 5 周主实验与失败分析，第 6 周整理复现 | §8 时间线 |

## 8. 时间线（按课件 6 周节奏；期末日期待课程发布）

- 11.02–11.09：环境、基线冒烟、中期报告
- 11.10–11.23：实现分配与三种权重控制，跑 H1 核心四组（关键消融）
- 11.24–11.30：H2/H3 主实验 + 失败分析
- 12.01–12.07：补种子、第二模型族（可选）、整理复现材料与报告

## 9. 环境与冒烟测试实测（2026-11-02）

- pro5k 是腾讯云 TI-ONE 的 Kubernetes Pod（容器），不是宿主机；只有 `/home/tione/notebook`（7 TB 数据盘）在重启后保留，根文件系统是临时的 overlay。
- 环境隔离：用 uv venv `/home/tione/notebook/rlvr_alloc/.venv_pin`，没有用 conda/docker。按 verl 0.9.1 官方锁定版本安装：torch 2.11+cu130 / vLLM 0.24.0 / transformers 5.9.0。`.venv`（vLLM 0.32）与 verl 不兼容，已弃用。
- 模型从 ModelScope 下载（27 MB/s），数据集走 hf-mirror；huggingface.co 下载文件会卡住。
- 坑：
  1. verl 0.9.1 需用 `python -m verl.trainer.main_ppo trainer.use_v1=False`；
  2. 运行目录下不能放 `dl.py`，否则 Ray worker 会把它当作 `dl` 模块导入执行；
  3. 6、7 号卡显示的"100% 利用率"是计数器残留，实测 bf16 算力 203 TFLOPS，卡是空闲的。
- G0 冒烟（2×GPU，128 题×8 条，最大回答长度 3072，SDPA，无去 padding）：**约 455 s/步**，其中生成 46–57 s、旧策略 log-prob 97 s、actor 更新 307 s；1.3M token/步；回答截断率 10–12%；初始奖励均值 −0.91，即训练集准确率约 4%。
- flash-attn 2.8.3 已为 sm_120 从源码编译（需设置 `FLASH_ATTENTION_FORCE_BUILD=TRUE`，否则安装脚本会去 GitHub 下载预编译包并失败）。

### 数据（最终版）

- 训练集 10,662 题 = DAPO-17k 下采样 5,331 题 + MATH train Level 3–5 共 5,331 题（来源 1:1）；验证集 500 题（两个来源各 250）；测试集 MATH500 / AIME24 / AIME25 / AMC23。
- 去污染：14 题与测试集重合，已剔除。MATH 答案取 solution 中最后一个 `\boxed{}`（括号匹配）。
- 奖励函数 `scripts/reward.py`：先用 verl 的 math_dapo（"Answer:" 行 + 规范化字符串比较）；判错时再用 math_verify 做符号等价兜底（7/2 = \frac{7}{2}），长度超过 120 字符时跳过 sympy，防止卡死。

### 基座模型通过率（Qwen2.5-Math-1.5B，pass@8，温度 1.0，每个来源 500 题）

| 子集 | 平均 p | 8 次全错 | 8 次全对 |
|---|---|---|---|
| DAPO | 0.066 | 65.8% | 0% |
| MATH L3 / L4 / L5 | 0.293 / 0.207 / 0.120 | 11.6% / 26.3% / 52.3% | 0% |
| 合计（1:1） | 0.132 | **49.0%** | 0% |

→ 均匀采样时约一半的组优势为零，是本研究动机的直接实测证据；按 1:1 配比确定训练集。

### 预算（实测，flash-attn + 去 padding，2×GPU）

- 冒烟 smoke_fa：**117–133 s/步**（生成 43–53 s / log-prob 17–19 s / 更新 57–60 s），约 1.3M token/步，吞吐约 5.2k token/s/卡，初始奖励 −0.81（准确率约 9.5%）。
- 单 run 200 步（约 2.4 epoch）≈ 7 h，考虑回答变长按 8–10 h 计。
- H1 核心 12 run ≈ 100 卡对·小时：仅 6、7 号卡约 4 天，4 卡约 2 天；全部 G0–G6 × 3 种子约需 7 天（2 卡）。

## 7. 文献（已核对摘要页）

- GRPO: DeepSeekMath, arXiv:2402.03300
- DAPO: arXiv:2503.14476（§3.2 动态采样：过滤准确率为 0/1 的组）
- Online Difficulty Filtering: arXiv:2504.03380（EACL 2026）
- GRESO: arXiv:2506.02177
- AR3PO: arXiv:2509.25808
- V0.5: arXiv:2603.10848
- HORA: arXiv:2605.07114
- Pilot-Commit: arXiv:2605.26606（仅看过检索摘要，待核对）
- GRPO/Dr.GRPO/DAPO 统一视角: arXiv:2607.00152（待核对）
- ThinkPrior: arXiv:2609.09075（待核对）
- VSR（Neyman 分配重置状态）: arXiv:2610.15888（待核对）
- SEC: arXiv:2505.14970
- ⚠️ SARA (2607.26253) 与 PAIR (2608.11368) 作者列表相同且身份无法核实，暂不作为主要引用

## 10 第二轮计划（2026-11-05）

依据：H1 四组每组 2 个种子（修复 socket 后的运行）的验证集结果都在 38%–39%，组间差别没有超出种子波动，ρ 无法解释。结果和机制分析见配套文档 6.1、6.2 节，模拟脚本 `code/scripts/headroom_sim.py`，日志汇总 `code/scripts/analyze_h1.py`。

判断：p(1−p) 和 Neyman 都把补采给了 p≈0.5 的题，这些题本来就不缺信号，所以零优势组不降反升（全错组 36.0% → 38.8%）。H1 的拆分需要一个处理强度够大的规则才有意义。

Tier 1（代码已完成，22 个测试通过；排在 G0_s0、G4_s0 重跑之后，先冒烟 3 步，通过后自动开始。G7–G10 用 Jeffreys 先验 Beta(0.5, 0.5)）：

| 组 | 内容 | 假设 | 判据 |
| --- | --- | --- | --- |
| G7 | 试采 + 命中效用，implicit，n_max=16 | 零优势组减少后准确率或 Pass@K 提高 | 零优势组比 G0 低 3 点以上；准确率差异大于种子波动 |
| G8 | 同 G7，corrected | H1：只保留采样变化 | 与 G7、G9 一起算 ρ |
| G9 | 每题 8 条，权重取自命中效用规则 | H1：只保留权重变化 | 同上 |
| G10 | 用历史后验从 2 倍候选中选题，每题 8 条 | 选题比分配更能减少零优势组 | 模拟预测零优势组约 21%（模拟假设 p 不变，偏乐观）；注意覆盖率 |
| G1 | DAPO 动态采样（已实现） | 已有方法基线 | 按累计 token 对齐比较 |

降级：G5、G6（H2、H3）等 G7–G9 结果后再定，模拟显示 Neyman 比 p(1−p) 更温和。

校准：命中效用对应 HORA 和 Knapsack RL，选题对应 GRESO 和 Online Difficulty Filtering，都不是本组提出的。本组的贡献是拆分对照和对方差类规则为何无效的定量解释。待阅读 VIP 原文，确认它与本组第一轮结论不同的原因。

### Checklist 2026-11-05 00:30

- 漂移：第一轮只跑了 H1 四组，G1、G5、G6 未跑；下一步不是加种子，而是换规则。
- 运行：GPU 0–3 上 G2_s2、G3_s2 正常；G0_s0、G4_s0 重跑排在其后；GPU 4–6 是 Assembly 任务；GPU 7 空闲，但用户要求只用 4 张卡。
- 预算：第二轮 15 次运行在 4 张卡上约 2 天，距离期末充足。
- 待办：实现 G7–G10；3 个种子齐后用第 200 步 checkpoint 评测测试集并加 Pass@K；PPT 备份页 corrected 公式待更新。
