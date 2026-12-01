# Stronghold

本分支 `adhoc/boss17-only` 已扩展为 **boss_17 专家教师 + 按 Boss 路由的策略蒸馏**：遇到 boss_17 的决策向专家教师学习，其余决策向当前阶段初始权重自蒸馏；隐藏核心回合使用隐藏 Boss 身份，因此不会误用 boss_17 教师。单人普通 Boss 池已恢复为标准的 10 Boss 随机池。

保留原有 hard / abyss 训练配方，从原模型权重开始依次蒸馏两个阶段：

```sh
INIT_CKPT=checkpoints/v2feat_14m_bc01_abyss_ft200_best.pt \
RUN_ID=run01 DEVICE=cuda:0 bash scripts/train_distill.sh all
```

输出为 `distill_run01_{hard,abyss}_{last,best}.pt`，日志为 `logs/distill_run01_<stage>.log`。`DISTILL_COEF` 与 `DISTILL_SELF_COEF` 分别控制教师和自蒸馏组权重；`eval_boss17 [ckpt...]` 可用相同 seed 对比多个权重。若仍要重跑旧的纯 boss_17 专家实验，先执行 `git checkout ea0cace -- simulator/engine/data/versions/act3autochess-v3_1/config.json`，再使用 `train_boss17.sh`；该脚本会检查并拒绝在标准多 Boss 池上误启动。

### 在 Slurm 集群上运行

`scripts/slurm/` 只是集群适配层，训练配方仍完全由 `scripts/train_distill.sh` 定义。登录节点没有 GPU，也不装 `nvidia-smi`，所有 GPU 工作都必须经 `sbatch` 提交。

首次部署（在登录节点执行一次）：

```sh
module load miniforge/25.3.1          # 该集群 module 版 python 缺 _ctypes，必须用 miniforge
python -m venv .venv && . .venv/bin/activate

# 关键：dg50 的卡是 RTX 5090（Blackwell, sm_120），必须用 cu128 的 torch。
# cu124 只到 sm_90，运行时直接报 "no kernel image is available for execution on the device"。
pip install --no-cache-dir \
  "https://mirrors.aliyun.com/pytorch-wheels/cu128/torch-2.7.1%2Bcu128-cp312-cp312-manylinux_2_28_x86_64.whl" \
  -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple numpy psutil pytest orjson
pip install -e .

mkdir -p .tools/node && cd .tools
curl -fsSL -o node.tar.xz \
  https://registry.npmmirror.com/-/binary/node/v22.20.0/node-v22.20.0-linux-x64.tar.xz
tar -xJf node.tar.xz -C node --strip-components=1 && rm -f node.tar.xz && cd ..
```

提交（必须在仓库根目录，`--output` 是相对路径）：

```sh
sbatch scripts/slurm/smoke.sbatch          # 7 轮冒烟，先验证 GPU / Node / 蒸馏路由
sbatch scripts/slurm/distill.sbatch        # 正式训练（hard -> abyss）

# 分两段提交，排期更容易拿到卡
H=$(sbatch --parsable --job-name=distill-hard  --time=08:00:00 scripts/slurm/distill.sbatch)
STAGE=abyss sbatch --job-name=distill-abyss --time=16:00:00 \
  --dependency=afterok:${H} scripts/slurm/distill.sbatch

sbatch scripts/slurm/eval_boss17.sbatch    # 逐 Boss 评测
```

`torch 2.6.0` 在 PyPI 上的 Linux wheel 自带 cu124 运行时，与权重训练环境一致，因此不需要 `module load cuda`。直连清华 PyPI 与 npmmirror 均可用，无需代理。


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
