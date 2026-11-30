# text-ts

用外部搜索文本辅助单变量多步预测。数值侧以 SpecTF 频域路径为主干。正式文本实验共用 Qwen3.5-9B；独立冒烟入口使用 Qwen3.5-4B。数据、模型快照、缓存、指标和 checkpoint 都保存在运行机的仓库外。完整研究设计和九域下载清单见 [实验协议](EXPERIMENT_PLAN.md)。

## 运行环境和输入

在 Linux 运行机使用 Python 3.10 和适配该机驱动的 PyTorch。以下命令在仓库根目录执行。已有经过验证的环境可直接使用。新环境用清华源安装 `requirements.txt`。GPU 作业先查空闲显存和在用进程，再在专属 tmux 会话中启动。

```bash
python -m pip install --index-url https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
nvidia-smi
tmux new -s text-ts-experiments
```

训练入口读取单个域的外部 CSV。必需列为 `date, OT, Final_Search_4`，Public_Health 另需 `YEAR, WEEK`。Environment 先在外部解压出 CSV。按协议下载的目录可这样设置，以下示例使用 Bash：

```bash
export TEXT_TS_ASSETS="${TEXT_TS_ASSETS:-$HOME/text-ts-assets}"
export TEXT_TS_WORK="${TEXT_TS_WORK:-$HOME/text-ts-runs}"
export DATA_FILE="$TEXT_TS_ASSETS/data/MM-TSFlib/data/Economy/US_TradeBalance_Month.csv"
export MODEL_DIR="$TEXT_TS_ASSETS/models/Qwen3.5-9B"
export CUDA_VISIBLE_DEVICES="${GPU_ID:?set GPU_ID to the reviewed device index}"
common=(--csv "$DATA_FILE" --domain Economy --model "$MODEL_DIR" --cache "$TEXT_TS_WORK/cache"
        --out "$TEXT_TS_WORK/results" --device cuda:0 --seeds 0 1 2 --batch 32 --micro 1)
```

正式默认主协议为完整序列的 70% 训练、余下约 10% 验证和 20% 测试。同域各组共享起点、训练尺度和预测长度。月度默认 8→6，周度 24→12，日度 96→48。可用 `--history L --horizon H` 指定。按旧 AQI 子集复核时显式传 `--protocol aqi-pilot`，该入口包含数值预训练和验证。在比较表中保留 protocol。训练只按验证 MSE 早停。主入口默认只计算验证指标，锁定对照后追加相同命令和 `--test`，它会重载最佳 checkpoint。

九域外部 CSV 都就绪后，可以用同一命令逐域运行某个阶段。脚本会先核对九个路径，Environment 对应已解压的 `Environment/NewYork_AQI_Day.csv`。

```bash
export MMTS_DATA="$TEXT_TS_ASSETS/data/MM-TSFlib/data"
bash scripts/nine_domains.sh --stage raw --model "$MODEL_DIR" --cache "$TEXT_TS_WORK/cache" \
  --out "$TEXT_TS_WORK/results" --device cuda:0 --seeds 0 1 2 --batch 32 --micro 1
```

## 各轮实验命令

| 阶段 | 入口 | 组成 |
|---|---|---|
| 数值与文本对照 | `--stage baselines` | E0、宽 512 的纯数值 iTransformer、TaTS 式文本辅助变量、SpecTF 式仅文本 K/V |
| 第一轮 | `--stage raw` | P/D/F 分别配 Attn、Gate，共六组 |
| 第二轮 | `--stage teacher --experiment D-Attn` | R0，R3/R4 的冻结 A 和 B |
| 教师对照 | `--stage teacher-controls --experiment D-Attn --readout A` | R1、R2、仅教师 R4，使用入围读出 |
| 教师微调 | `--stage lora --experiment D-Attn` | R3、R4，各做冻结 A 与 LoRA-A |
| 第三轮 | `--stage stats --experiment D-Attn --route R3 --readout A` | 教师开关 × 六项观测开关，加 E0 和 E0＋六项 |
| 扩展 | `--stage extensions --experiment D-Attn --route R3` | TESS 式四个结构化字段、VoT 式教师独立 H 步轨迹、教师轨迹与 E0 门控融合 |

表中 `D-Attn` 是命令示例。第一轮分别从验证结果中选择一个 Attn 和一个 Gate，后续用实际入围名称替换。R1 为历史摘要，R2 加历史图，R3 为历史摘要＋搜索片段，R4 再加同一历史图。B 在整窗生成一句后只重编码该句。A 取多模态输入末位表示。LoRA 对语言完整自注意力层的 Q/V 做秩 8、alpha 16、dropout 0.05 的适配，底座和视觉编码器冻结。有效 batch 由梯度累积保证；冻结/微调对照保持相同的 `--micro`。轨迹教师输出原单位数值，按训练尺度转换后进入指标或融合头。

```bash
python -u -m text_ts.run "${common[@]}" --stage baselines
python -u -m text_ts.run "${common[@]}" --stage raw
python -u -m text_ts.run "${common[@]}" --experiment F-Attn --availability
python -u -m text_ts.run "${common[@]}" --stage teacher --experiment D-Attn
python -u -m text_ts.run "${common[@]}" --stage lora --experiment D-Attn
```

在 `--stage single`（默认）中可自由组合已实现模块。例如 `--experiment D-Gate --route R4 --readout B --teacher-only` 关闭逐日期原文，保留来自历史、搜索和图的单句条件。若入围教师为 LoRA 版，第三轮应固定同一份已训教师表示：逐域、逐种子将对应 LoRA 运行的 `best.pt` 作为 `--fixed-adapter` 传给 `--stage stats`，并只指定该种子。程序核对来源、基础模型、训练窗和种子。

`TaTS` 和 `SpecTF-text` 是共享 Qwen 原文与当前数据协议的受控架构对照。原论文实现及早期历史成绩单列。E0 的数值核心另有可选的上游权重对照工具 `python -m text_ts.check_spectrum --help`，正常实验独立于上游代码。

## 指标、重跑与最终组合

每个配置按指纹保存，包含数据版本、模型文件指纹、代码、尺度、L/H、种子、训练预算和模块开关。各运行目录有 `best.pt`、`result.json` 和包含逐窗 ID、标准化真值及预测的 `val.npz`；显式评测时另有 `test.npz`。缓存写入与 checkpoint 替换是原子的，同一配置并发使用文件锁。中断后重用已完成特征和最佳 checkpoint；未完成的训练阶段可从头安全重跑。统计汇总按种子计算样本标准差，九域三种子齐备后给出等权验证分数。

```bash
python -m text_ts.report --out "$TEXT_TS_WORK/results" --split val
python -m text_ts.compare --candidate "$candidate_run" --reference "$reference_run" --split val
```

`compare` 两侧可传入多个运行目录。它逐域逐种子核对数据、窗口、真值、预算后输出 MSE/MAE 差值，负值代表候选误差更低。

前三轮正式验证完成后，用下列命令保存第四轮的单一候选和已有最强参照。此命令只读取验证结果。

```bash
python -m text_ts.final_plan --out "$TEXT_TS_WORK/results" --save "$TEXT_TS_WORK/fourth-round-plan.json"
```

输出 `waiting_for_validation` 时查看 `missing` 或 `missing_baselines`。输出 `reuse_validation` 时从 `candidate.existing_runs` 复用验证结果。输出 `validate_one_candidate` 时，将 `candidate.run_flags` 传给单组训练入口，沿用各域原有参数和种子，只补未完成的验证。文件中的 `direct` 表示在选中架构上实测过，`transfer` 表示依据其他架构提出的假设。用保存的 `previous_best` 作比较；验证阶段结束后才评测锁定模型。完整步骤见[第四轮实验协议](EXPERIMENT_PLAN.md#6-第四轮--最终组合实验)。

## 单域冒烟

在外部准备一份 Economy CSV 和 Qwen3.5-4B。下面的命令覆盖核心架构、教师开关、两种读出、LoRA、六项统计、扩展、checkpoint 重载和缺文退化检查。每个配置每个切分只取一个真实窗口，使用种子 0，训练配置只更新一个有效 batch。CPU 可用；GPU 运行前检查显存。正式实验和冒烟的目录与模型尺寸分别校验。

```bash
python -u -m text_ts.smoke --domain Economy --csv "$DATA_FILE" \
  --model "$TEXT_TS_ASSETS/models/Qwen3.5-4B" --cache "$TEXT_TS_WORK/smoke-cache" \
  --out "$TEXT_TS_WORK/smoke-results" --device cpu
python -m text_ts.report --out "$TEXT_TS_WORK/smoke-results" --smoke --split test
```

单独检查教师输出及冻结权重的梯度边界，可以使用 `python -m text_ts.check_teacher --help`。源数据网页的实际发布时间尚未逐条验证。完整运行需要在目标硬件单独确定可容纳的微批量。
