# Stronghold

## 教师行为的确定性规则提炼实验

`exp/rule-distillation` 提供不依赖 checkpoint、PyTorch 或 LLM API 的规则策略，
默认策略为完成 3,000 局模拟器评测的冻结版本 `v3`，
实验聚焦非 `boss_17` 的通用行为，最终测试保持标准全 Boss 池。
分析工具、原始轨迹、评测数据和实验报告单独保存在仓库外，不作为运行依赖。
接口每行接收 `{"frame": <玩家观测>, "prep_steps": 0}`，返回合法动作索引及动作内容。
从仓库根目录运行，需要随仓库提供的公开静态游戏数据；相同观测产生相同动作。

```sh
python3 -m stronghold_rules --variant v3 < observations.jsonl
```

本分支 `adhoc/boss17-only` 已扩展为 **boss_17 专家教师 + 按 Boss 路由的策略蒸馏**：遇到 boss_17 的决策向专家教师学习，其余决策向当前阶段初始权重自蒸馏；隐藏核心回合使用隐藏 Boss 身份，因此不会误用 boss_17 教师。单人普通 Boss 池已恢复为标准的 10 Boss 随机池。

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
