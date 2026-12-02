# Stronghold

明日方舟「卫戍协议」无界面模拟器与策略训练工具，规则版本为 `act3autochess@V3_1`。
支持行为克隆（BC）、PPO 和策略蒸馏；主分支提供约 14M 参数的策略模型。

## 环境

需要 Python 3.10+、Node.js 22+；GPU 训练需安装与 CUDA 环境匹配的 PyTorch。
以下命令均在仓库根目录执行：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]' numpy
# 另行安装适合本机的 PyTorch；orjson 为可选加速依赖。
```

Node.js 可放在 PATH 或 `.tools/node/bin/node`，也可用 `STRONGHOLD_NODE` 指定。

## 训练与评测

```bash
# BC 初始化，再训练 normal → hard → abyss
DEVICE=cuda:0 bash scripts/train_v2.sh all

# 纯 PPO 冷启动：easy → normal → hard → abyss
RUN_ID=run01 DEVICE=cuda:0 bash scripts/train_v2_cold.sh all

# 评测指定权重的单人 L15–L20 胜率
DEVICE=cuda:0 bash scripts/train_v2.sh eval_abyss checkpoints/model.pt
```

参数通过环境变量覆盖，详见各脚本。训练胜率与目标难度评测胜率应分开比较。
权重和日志分别保存在 `checkpoints/`、`logs/`，不纳入 Git。

## 蒸馏与发布权重

主分支的 `scripts/train_distill.sh` 提供按 Boss 路由的教师蒸馏，保留 hard → abyss 配方。
小模型训练位于 [exp/distill-small 分支](https://github.com/hyouv/strong/tree/exp/distill-small)，
学生通过动作分布 KL 和价值回归直接向 14M 教师学习：

| 学生 | 参数量（含价值头） | 实验分支启动脚本 |
| --- | ---: | --- |
| 1M | 996,781 | `scripts/train_distill_1m.sh` |
| 0.1M | 99,325 | `scripts/train_distill_0_1m.sh` |
| 0.1M × 4 次循环 | 99,837 | `scripts/train_distill_0_1m_loop4.sh` |
| 10K | 9,889 | `scripts/train_distill_10k.sh` |

循环模型复用同一套 2 层 Transformer 计算 4 次。使用上述脚本或循环权重前，须切换到对应实验分支或发布标签。
[发布权重与评测结果](https://github.com/hyouv/strong/releases)的适用代码、配置和运行命令见各 Release。

## 开发

- `simulator/`：JS 引擎与无界面接口；`stronghold_sim/`：Python 客户端。
- `stronghold_rl/`：特征、策略模型与训练；`scripts/`：训练、评测和性能工具。
- `tests/`：回归测试，可运行 `node --test tests/*.mjs` 和 `python -m pytest -q`。

规则与修正见[校准说明](CALIBRATION_README.zh-CN.md)，性能测试见[性能文档](docs/SIMULATOR_PERFORMANCE.md)。
