# GRPO 采样预算分配：代码说明

本目录是课程大作业（路线 A）的实验代码。实验在 verl 0.9.1 上进行，研究计划见 `../PLAN.md`。

## 代码来源与自主改动

| 文件 | 来源 | 内容 |
| --- | --- | --- |
| `alloc/posterior.py` | 本组编写 | 每道题成功率的 Beta 后验，按访问折扣旧观测 |
| `alloc/rules.py` | 本组编写 | 分配规则 uniform / p1p / neyman / hit；按比例的整数分配，总量恰好等于预算；选题 |
| `alloc/weighting.py` | 本组编写 | 三种权重控制 implicit / corrected / reweight，通过逐样本缩放优势实现 |
| `alloc/trainer_head.py.in` | 本组编写 | `AllocRayPPOTrainer` 的配置与辅助方法：试采、补采、动态采样、权重控制、指标 |
| `alloc/trainer.py` | **生成文件** | 由 `tools/make_trainer.py` 生成：上面的头文件 + verl 0.9.1 `RayPPOTrainer.fit`（Apache-2.0）。`fit` 只有两处改动，标在 `# [ALLOC]` 与 `# [/ALLOC]` 之间 |
| `alloc/main.py` | 本组编写 | 入口：沿用 verl `main_ppo`，在 Ray actor 内把训练器替换为 `AllocRayPPOTrainer` |
| `tools/make_trainer.py` | 本组编写 | 从 verl 源码取出 `fit` 并打两处补丁，每处锚点都断言只匹配一次 |
| `scripts/prep_data.py` | 本组编写 | 构建训练、验证、测试集，去污染 |
| `scripts/reward.py` | 本组编写，调用 verl `math_dapo` 与 `math_verify` | 奖励：字符串匹配，判错后再做符号等价判断 |
| `scripts/passrate.py` | 本组编写 | 基座模型 pass@8 通过率测量 |
| `run_exp.sh` | 本组编写 | 每个实验组一套 hydra 参数 |

`fit` 的两处改动：

1. **生成**：原来每题固定复制 `rollout.n` 份再生成，改为调用 `_alloc_rollout`。该函数按分配规则先试采、再补采，或者做 DAPO 动态采样，并在 vLLM 休眠前完成全部生成。REMAX 分支被删掉，因为本项目只用 GRPO。
2. **优势计算之后**：调用 `_apply_weight_control`。verl 的裁剪损失（含 dual-clip）对优势的正数缩放是齐次的，所以逐样本缩放优势等价于逐样本调整损失权重。这个性质由 `tests/test_alloc.py` 检验。

## 实验组

所有组每步都是 128 题 × 8 条，即 1,024 条回答（G1 的额外生成另计），每步只做一次更新（`ppo_mini_batch_size = train_batch_size`），数据、奖励和评测完全相同。

| 组 | `run_exp.sh` 中的参数 |
| --- | --- |
| G0 GRPO | `rule=uniform weight=implicit` |
| G1 DAPO 动态采样 | `rule=ds weight=implicit` |
| G2 按 p(1−p) 分配 | `rule=p1p weight=implicit` |
| G3 分配-校正 | `rule=p1p weight=corrected` |
| G4 只重加权 | `rule=uniform weight=reweight weight_rule=p1p` |
| G5 Neyman | `rule=neyman weight=corrected` |
| G6a / G6b | G2 / G5，加 `algorithm.norm_adv_by_std_in_grpo=False`（Dr.GRPO） |
| G7 命中效用分配 | `rule=hit weight=implicit` |
| G8 命中效用-校正 | `rule=hit weight=corrected` |
| G9 只重加权（命中效用） | `rule=uniform weight=reweight weight_rule=hit` |
| G10 选题 | `rule=uniform weight=implicit select_pool=2` |
| G11 信息最优分配 | `rule=fisher weight=implicit`（试采后按后验 E[p(1−p)] 从高到低补到 16 条） |

G0–G6 使用经验贝叶斯先验 Beta(0.81, 5.29)。它由基座模型在 1,000 道训练题上的 pass@8 按矩估计拟合得到（`exps/passrate`）；没有用到测试集。G7–G11 使用 Jeffreys 先验 Beta(0.5, 0.5)：训练后期正确率分布移向两端，固定在均值 0.13 的先验会把已经全对的题误判成中等难度（`scripts/headroom_sim.py`）。

## 复现命令（pro5k）

```bash
# 环境：verl 0.9.1 官方锁定版本 + 从源码编译的 flash-attn（sm_120）
bash scripts/setup_env2.sh && bash scripts/build_fa.sh
# 数据
python scripts/dl.py && bash scripts/dl_model.sh && python scripts/prep_data.py
# 重新生成训练器（升级 verl 后必须执行）
python tools/make_trainer.py /home/tione/notebook/rlvr_alloc/.venv_pin/lib/python3.12/site-packages/verl/trainer/ppo/ray_trainer.py
# 单元测试
python -m pytest tests -q
# 一组实验：GROUP=G0..G6b，SEED=0/1/2
GROUP=G2 SEED=0 GPUS=6,7 STEPS=200 bash run_exp.sh
# 在一对 GPU 上依次跑若干个 组:种子；checkpoint 已到 STEPS 的跳过，已在运行的等它结束
GPUS=2,3 STEPS=200 setsid nohup bash scripts/queue.sh G2:0 G4:1 G2:1 > ../logs/queue_B.log 2>&1 &
```

每次运行在 `exps/<组>_s<种子>/` 下保存 `command`、`train.log` 和 checkpoint，TensorBoard 日志在 `tensorboard_log/rlvr_alloc/` 下。主要指标：

- `alloc/gen_tokens_cum`：累计生成 token 数，作为对比曲线的横轴
- `alloc/zero_adv_frac`：零优势组比例
- `alloc/coverage`：覆盖率
- `grad_share/*`：各难度桶的梯度份额
- `weight/*`：权重缩放的统计

## 运行目录的注意事项

- 运行目录下不能放名为 `dl.py` 的文件：Ray worker 会把它当作 `dl` 模块导入并执行。所以辅助脚本都放在 `scripts/` 里。
- 必须使用旧版训练器：参数里要有 `trainer.use_v1=False`，入口用 `python -m alloc.main`。
- 同一台机器上并行多个实验前，必须先执行 `python scripts/patch_verl.py`。每个实验各自启动本地 Ray 集群，第一个任务的 job id 都是 01000000，而 verl 用这个 id 命名权重同步的 socket，结果几个实验共用同一个路径。两个实验恰好同时同步权重时会互相收到对方的消息，G2_s0 和 G3_s0 就是这样在同一秒崩溃的。打补丁后，socket 改用 `run_exp.sh` 为每次运行设置的 `VERL_ZMQ_TAG` 命名。
- `run_exp.sh` 默认 `trainer.resume_mode=disable`。verl 默认的 `auto` 会从同名目录下的旧 checkpoint 接着跑，但分配器的后验状态没有存进 checkpoint，接着跑和从头跑的结果并不等价。
- vLLM 必须是 0.24.0。0.32 版与 verl 0.9.1 在共享词嵌入的权重同步上不兼容。
