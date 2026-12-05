# MM-TSFlib 自主研究工程

工程在目标机上运行。Codex 调用固定版本的 ARIS 技能来设计候选，控制器管理搜索与预算，GPU Runner 执行，固定评测器负责计分。搜索阶段只使用验证指标。最终锁定后自动评测九域，报告是否在至少六个域上超过已登记的同协议基线。

## 接收与安装

目标机需要 Linux x86_64、已配置驱动的 NVIDIA GPU、Python 3.10 的 Conda 环境、Node.js/npm、Git、`bwrap`、`tmux`、`curl`、`bsdtar` 和可用的非特权用户命名空间。在目标机克隆交付仓库，将以下示例中的 `OWNER/REPOSITORY` 换成实际的 GitHub 仓库名。

```bash
git clone https://github.com/OWNER/REPOSITORY.git text-ts
cd text-ts
cp configs/research.example.json research.local.json
cp .env.example .env
chmod 600 .env
```

编辑 `research.local.json` 中的资产与输出路径、可用 GPU 下标、空闲显存门槛和预算。编辑 `.env`，填入中转站 HTTPS Base URL、具有用量上限的项目 Key 和中转站实际提供的 Responses 模型 ID。Key 的硬金额上限应在中转站账户侧配置。工程本身限制 Agent 调用次数、单次时长、实验次数和 GPU 小时。

在目标机的 `tmux` 内激活 Conda 环境。默认通过清华 PyPI 镜像安装 Python 依赖。已有资产的机器可以用 `--use-existing-assets` 校验 Codex 版本并跳过下载和安装。

```bash
set -a
source .env
set +a

bash scripts/setup.sh research.local.json
bash scripts/preflight.sh research.local.json --relay
bash scripts/smoke_test.sh research.local.json mmts-nine-v1
```

Setup 固定 Codex CLI、ARIS、SpecTF、MM-TSFlib、Qwen3.5-9B 和 GPT-2 的版本。预检核对九域原始文件 SHA-256、模型分片、依赖、授权 GPU 和沙箱内的 CUDA。加 `--relay` 后会让 Codex 写一个文件并通过工具读回，再验证结构化返回。冒烟在 Economy 上跑一个纯数值、一组原版 SpecTF 和一组 Qwen3.5-9B 文本模型，每组只训练一个有效 batch。文本冒烟与正式实验共用同一份 9B 快照。正式启动会复用同 ID 已成功的冒烟记录。

## 启动与接回

```bash
bash scripts/start.sh research.local.json mmts-nine-v1
python -m research status ~/text-ts-runs/research/mmts-nine-v1
bash scripts/resume.sh ~/text-ts-runs/research/mmts-nine-v1
```

每个脚本打印目标运行目录及 `tmux` 接入命令。重启前在当前 shell 重新加载 `.env`。输出路径以自己的配置为准。控制器只允许一个进程持有运行锁。GPU Worker 拿到指定显卡的文件锁后重新检查空闲显存和其他计算进程。同一运行串行提交实验，配置里的 GPU 列表作为可用设备池。锁协调同账号下的本工程实例；共享主机上的其他用户和外部调度器仍由 CUDA 资源分配策略协调。

恢复会先收取已经落盘的结果，再接回仍持锁的任务。异常退出的任务按剩余预算和重试次数处理。已保存的完整 checkpoint 可以复用，训练过程中的优化器状态仍以任务为单位重跑。代码、模型指纹和基线协议变化后，使用新 ID 启动新研究。若搜索已锁定，`resume.sh` 直接继续最终评测。也可用 `bash scripts/finalize.sh <run-directory>` 恢复同一份锁定清单的评测。

## 搜索规则

- 先跑 E0、iTransformer、TaTS 式对照、原版 SpecTF 和逐日期文本门控起点。原版 SpecTF 使用固定的上游模型模块、六层 GPT-2 文本特征和本工程统一的九域划分。
- ARIS 的 `idea-creator`、`experiment-plan` 和 `experiment-bridge` 为 Codex 提供候选设计与实施流程。Codex 提交结构化候选，可切换 P/D/F、注意力/门控、教师读出和数值统计，也可改 `text_ts/candidate.py`。在配置授权时可以尝试 LoRA。控制器持有代码审查、运行和评价权。
- 候选先做冒烟和代表域筛选，再对九域复跑共同种子。晋级按胜出域数、九域等权相对 MSE 依次比较。验证分数接近时可以按相同的追加种子复核。所有试验使用配置锁定的预算，测试成绩从未进入选型流程。
- 数值历史、文本输入和监督提前切分。GPU 沙箱只挂载所需代码、模型和开发集文件。最终评测逐预测起点发送当时可见的历史输入，未来标签留在外部计分进程。诊断分为真实文本、去除报告和报告向前错位一格三组，复用同一模型权重。
- 数据隔离以目标主机、受信的控制器与操作系统权限为边界。公开 benchmark 的结论还依赖原始文本是否在预测时点可见。完整实验协议见 [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md)。

### 加入更多强基线

可在 `protocol.references` 登记外部基线预测文件，键为基线名，值为目标机文件路径。在新研究启动前准备好文件。结构如下，每个基线需要覆盖九域、正式与额外种子以及 val/test 两个 split。数值是用本协议训练段统计量标准化后的预测，`ids` 按预测起点顺序排列。

```json
{
  "source": "baseline name, implementation revision and reference URL",
  "dataset": "e789ce78c9bafd8e3ba0d8850f9ad2becbe83548",
  "scale": "train-standardized",
  "forecasts": [
    {
      "domain": "Economy",
      "seed": 0,
      "split": "val",
      "lookback": 8,
      "horizon": 6,
      "ids": ["forecast-origin-id"],
      "prediction": [[0.1, 0.2, 0.2, 0.3, 0.3, 0.4]]
    }
  ]
}
```

这里的一行只示意格式。控制器核对窗口和覆盖，固定评测器用内部真值重新计算分数。目标达成表示超过本次登记的同协议方法。要对外主张某域 SOTA，需要把该领域符合相同协议的最强对手纳入登记并说明比较范围。

## 去哪里取结果

| 路径 | 内容 |
| --- | --- |
| `validation.json` | 当前最佳验证结果、完整基线和候选历史 |
| `state.sqlite`、`jobs/` | 可恢复状态、逐任务日志、预测和验证最优 checkpoint |
| `agent/round-*/codex.log` | 候选决策的结构化事件记录 |
| `final.lock.json` | 最终代码提交、固定配置、种子、协议指纹和 checkpoint 哈希 |
| `final/REPORT.md` 与 `final/report.json` | 九域成绩、达到的胜出域数、每种子指标和文本干预 |
| `final/selected-source.tar.gz` 与 `final/Research-Wiki.md` | 选中的完整源码和研究历史 |

交接时可以只回传报告、锁定清单、研究记录和源码包。最终权重在锁定清单所列任务对应的 `jobs/<job-id>/worker/checkpoint.pt`。从源码包重建新运行时先置入 Git 并提交一次，以便控制器记录源代码版本。

## 验收

本地可用标准库运行 `python -m unittest discover -s tests -p test_research_controller.py -v`，验证候选晋级、Git 写入边界、因果输入、锁定和恢复。目标机按顺序运行预检、真实模型冒烟和小预算完整研究，再扩展正式预算。真实 GPU 和中转链路的结果以目标机日志为准。
