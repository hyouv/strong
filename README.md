# Stronghold

## 小模型蒸馏实验（exp/distill-small）

当前分支统一保留 1M、0.1M 和 10K 三个学生配置，均直接向 v0.7.0 的 14M 教师学习。
10K 配置为 `d_model=4, n_heads=1, n_layers=2, dim_ff=56`，共 **9,889 参数**（含价值头）。
它沿用既有蒸馏目标、轨迹混合和评测流程，用于检验极窄表示的容量极限。

```bash
RUN_ID=run01 DEVICE=cuda:1 bash scripts/train_distill_10k.sh
```

默认 400 次更新，每次 120 局，每 10 次更新评测 400 局；日志实时显示并保存到
`logs/distill_10k_run01.log`，权重及记录位于 `checkpoints/distill_10k_run01/`。
`best.pt` 按学生深渊胜率选取，`last.pt` 每次更新保存。相同 RUN_ID 已有输出时会拒绝覆盖。
Python 入口可以通过 `--student-size 1m|0.1m|10k` 选择结构。

## 14M → 0.1M 超小模型实验

`distill-0.1M` 标签对应 **99,325 参数**学生（含价值头）：
`d_model=32, n_heads=4, n_layers=2, dim_ff=64`。继续使用 v0.7.0 的 14M 模型作教师，
沿用下述轨迹混合、KL/价值蒸馏和评测配方，比较进一步缩小容量的影响。

```bash
RUN_ID=run01 DEVICE=cuda:1 bash scripts/train_distill_0_1m.sh
```

日志实时显示并保存至 `logs/distill_0_1m_run01.log`；权重及实验记录在
`checkpoints/distill_0_1m_run01/`，不会覆盖旧 1M 实验。默认 400 次更新，每次 120 局，
每 10 次更新评测 400 局。该学生独立随机初始化，不依赖 1M 学生权重。

1M 的发布版本为 **v0.7.1 / distill-1M**，固定在 `d003bbea6a164d3ba1b97fd822b77510c93dc018`。
仍可用原来的 `train_distill_1m.sh` 运行 1M 配方。

## 14M → 1M 模型蒸馏实验

`scripts/train_distill_1m.sh` 提供原 1M 配方，教师默认是 v0.7.0 的
`checkpoints/distill_run02_abyss_best.pt`。学生独立随机初始化，结构为
`d_model=128, n_heads=4, n_layers=3, dim_ff=368`，共 **996,781 参数**（含价值头）。
通过所有合法动作头的条件 KL 和教师价值回归学习，覆盖 L1–L20 与标准全 Boss 池。
前 20 次更新只采集教师轨迹，之后逐步加入学生轨迹，并由教师重新标注这些状态；第 200 次起学生轨迹占 50%。
此入口使用纯蒸馏目标，不执行 PPO，也不加载 14M 权重作为学生初始化。

```bash
RUN_ID=run01 DEVICE=cuda:0 bash scripts/train_distill_1m.sh
```

默认 400 次更新，每次 120 局、2 个训练 epoch；每 10 次更新进行 400 局独立学生评测
（L1–L20 各 20 局，T=0，关闭循环打断），按深渊胜率、再按总体胜率选择 best。
固定验证集用于训练选模，不替代最终独立种子的大评测。控制台实时显示并保存到
`logs/distill_1m_run01.log`；学生权重在 `checkpoints/distill_1m_run01/{best,last}.pt`，
该目录还保存冻结教师、参数配置和逐更新指标。已有运行目录非空时会拒绝覆盖，重新实验须换 RUN_ID。
可用 `UPDATES`、`WORKERS`、`EPISODES_PER_UPDATE`、`EVAL_EVERY`、`EVAL_EPISODES` 环境变量调整规模，
其余参数见 `python -m stronghold_rl.distill_small --help`，可直接追加到启动脚本后。

此前的 `adhoc/boss17-only` 实验已扩展为 **boss_17 专家教师 + 按 Boss 路由的策略蒸馏**：遇到 boss_17 的决策向专家教师学习，其余决策向当前阶段初始权重自蒸馏；隐藏核心回合使用隐藏 Boss 身份，因此不会误用 boss_17 教师。单人普通 Boss 池已恢复为标准的 10 Boss 随机池。

保留原有 hard / abyss 训练配方，从原模型权重开始依次蒸馏两个阶段：

```sh
INIT_CKPT=checkpoints/v2feat_14m_bc01_abyss_ft200_best.pt \
RUN_ID=run01 DEVICE=cuda:0 bash scripts/train_distill.sh all
```

输出为 `distill_run01_{hard,abyss}_{last,best}.pt`，日志为 `logs/distill_run01_<stage>.log`。`DISTILL_COEF` 与 `DISTILL_SELF_COEF` 分别控制教师和自蒸馏组权重；`eval_boss17 [ckpt...]` 可用相同 seed 对比多个权重。若仍要重跑旧的纯 boss_17 专家实验，先执行 `git checkout ea0cace -- simulator/engine/data/versions/act3autochess-v3_1/config.json`，再使用 `train_boss17.sh`；该脚本会检查并拒绝在标准多 Boss 池上误启动。

明日方舟「卫戍协议」无界面模拟器与 BC / PPO 训练工具，规则版本为 `act3autochess@V3_1`。当前 v2 模型默认约 14M 参数、121 个观测 token，支持 CUDA BF16。

## 环境

需要 Python 3.10+、Node.js 22+；训练脚本需要 CUDA 和对应版本的 PyTorch。以下命令均在仓库根目录执行：

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]' numpy
# 按本机 CUDA 环境安装 PyTorch；orjson 为可选加速依赖。
```

Node.js 可放在 PATH 或 `.tools/node/`，也可通过 `STRONGHOLD_NODE` 指定。

## 训练与评测

```sh
# BC 初始化，再依次训练 normal → hard → abyss
DEVICE=cuda:0 bash scripts/train_v2.sh all

# 纯 PPO 冷启动：easy → normal → hard → abyss
RUN_ID=run01 DEVICE=cuda:0 bash scripts/train_v2_cold.sh all

# 评测指定权重的单人 L15–20 胜率
DEVICE=cuda:0 bash scripts/train_v2.sh eval_abyss checkpoints/model.pt
```

可单独指定阶段；参数通过环境变量覆盖，详见脚本开头说明。冷启动续训使用相同 `RUN_ID`；`all` / `easy` 会从随机权重开始。默认评测 T=0、关闭循环打断，训练与评测胜率应分别比较。旧 `train_server_5m_v2*.sh` 命令保留为兼容入口。

[发布权重](https://github.com/hyouv/strong/releases)的适用代码版本与配置见对应 Release。权重放入 `checkpoints/`，日志位于 `logs/`，均不纳入 Git。

## 开发

- `simulator/`：JS 战斗引擎与无界面接口。
- `stronghold_sim/`：Python 模拟器客户端；`stronghold_rl/`：特征、模型、BC 与 PPO。
- `scripts/`：训练、评测与性能工具；`tests/`：回归测试。

```sh
node --test tests/*.mjs
python -m pytest -q
```

规则与本地修正见[校准说明](CALIBRATION_README.zh-CN.md)，性能测试见[性能文档](docs/SIMULATOR_PERFORMANCE.md)。
