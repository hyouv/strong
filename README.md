# Stronghold

本分支 `adhoc/boss17-only` 将单人普通 Boss 固定为矩兽，包含 BC、PPO 回放与评测；隐藏核心沿用原规则。运行 `RUN_ID=run01 DEVICE=cuda:0 bash scripts/train_boss17.sh all` 完成 BC → normal → hard → abyss。输出使用独立的 `boss17_run01_*` 路径；续训下一阶段时保留相同 `RUN_ID`。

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
