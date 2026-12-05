# text-ts · 多模态时间序列预测实验

本仓库用 MM-TSFlib 九个领域的搜索文本辅助单变量多步预测。纯数值基线 E0 将历史序列做 FFT，在频率之间做自注意力，再通过逆 FFT 得到未来 H 步。文本实验在同一主干上比较两种用法：将 Qwen 提取的文本特征加入注意力的 K/V，或通过门控修正数值预测。后续实验比较教师读出、历史图、LoRA 和六项历史统计特征。

**接收方从这里开始。** 按[目标机安装、验收、启动与恢复](AUTONOMOUS_RESEARCH.md)配置 `research.local.json` 和 `.env`。启动后，工程自行提出候选、运行验证实验、锁定方案并完成九域测试。

所有命令从运行机的仓库根目录执行。数据、模型快照、特征缓存、日志和 checkpoint 放在仓库外。各轮的研究问题、历史参照和架构选择规则见[实验协议](EXPERIMENT_PLAN.md)。

| 想做什么 | 需要准备 | 建议入口 |
|---|---|---|
| 先确认环境和数据能跑通 | Python 环境、Economy CSV；CPU 即可 | 第 5 节的 E0 最小冒烟 |
| 检查真实图文链路及 LoRA 梯度 | 上述条件＋Qwen3.5-4B | 第 5 节的 4B 冒烟 |
| 运行论文实验 | 九域 CSV、Qwen3.5-9B、一张有足够空闲显存的 GPU | 第 6 节的分轮运行命令 |

## 1. 接收源码并进入运行目录

以下命令面向 **Linux x86_64、Bash**。运行机需要 `curl`、CA 证书、`tmux`、`tar` 和 `sha256sum`。Ubuntu/Debian 如缺少工具，请由管理员通过该机的系统镜像安装 `curl ca-certificates tmux tar coreutils`。GPU 运行机还需可用的 NVIDIA 驱动。

拿到 checkout 的读者直接进入含 `requirements.txt` 的仓库根目录。如果双方通过源码包交付，提供方在自己的 checkout 运行 `git archive --format=tar.gz --prefix=text-ts/ -o "$HOME/text-ts-src.tar.gz" HEAD`，将这个包传到运行机的主目录。接收方执行：

```bash
mkdir -p "$HOME/projects"
tar -xzf "$HOME/text-ts-src.tar.gz" -C "$HOME/projects"
cd "$HOME/projects/text-ts"
```

从仓库根目录开启实验会话，下面各节均在**会话内的同一个 Bash** 中执行。断开连接后用 `tmux attach -t text-ts` 接回。

```bash
tmux new-session -s text-ts -c "$PWD" bash
```

```bash
test -f requirements.txt && test -f text_ts/run.py
export TEXT_TS_ENV="${TEXT_TS_ENV:-$HOME/.conda/envs/text-ts}"
export TEXT_TS_ASSETS="${TEXT_TS_ASSETS:-$HOME/text-ts-assets}"
export TEXT_TS_WORK="${TEXT_TS_WORK:-$HOME/text-ts-runs}"
export MMTS_DATA="$TEXT_TS_ASSETS/data/MM-TSFlib/data"
export DATA_FILE="$MMTS_DATA/Economy/US_TradeBalance_Month.csv"
export MODEL_DIR="$TEXT_TS_ASSETS/models/Qwen3.5-9B"
export SMOKE_MODEL="$TEXT_TS_ASSETS/models/Qwen3.5-4B"
mkdir -p "$MMTS_DATA" "$TEXT_TS_ASSETS/models" "$TEXT_TS_WORK/logs"
set -o pipefail
```

## 2. 从空环境安装依赖

已验证的配置为 Python 3.10、PyTorch 2.5.0、Transformers 5.2.0。Linux x86_64 的 PyPI PyTorch 2.5.0 wheel 依赖 CUDA 12.4 运行库。CPU 可直接使用这套环境；GPU 运行时需兼容驱动。项目通过 Transformers 在本进程内加载权重，LoRA 在仓库中实现。完整版本见[依赖文件](requirements.txt)。[PyTorch 2.5.0 发布信息](https://pypi.org/project/torch/2.5.0/) · [清华 Conda 镜像](https://mirrors.tuna.tsinghua.edu.cn/help/anaconda/)

已有 Conda 时使用其安装目录。空白机器可通过清华镜像引导安装 Miniconda：

```bash
if command -v conda >/dev/null 2>&1; then
  conda_root="$(conda info --base)"
else
  conda_root="$HOME/miniconda3"
  if [[ ! -x "$conda_root/bin/conda" ]]; then
    installer="$(mktemp)"
    curl -fL --retry 3 -o "$installer" \
      https://mirrors.tuna.tsinghua.edu.cn/anaconda/miniconda/Miniconda3-latest-Linux-x86_64.sh &&
      bash "$installer" -b -p "$conda_root"
  fi
fi
source "$conda_root/etc/profile.d/conda.sh"
```

创建项目专用环境。`libarchive` 提供后面解包 AQI 用的 `bsdtar`。再次登录时，重新设置第 1 节路径并激活同一个环境即可。

```bash
if [[ ! -f "$TEXT_TS_ENV/conda-meta/history" ]]; then
  conda create -y --prefix "$TEXT_TS_ENV" --override-channels \
    -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main python=3.10 pip libarchive
fi
conda activate "$TEXT_TS_ENV"
python -m pip install --index-url https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
python -m pip check
bsdtar --version
python - <<'PY'
import sys, torch, transformers
from huggingface_hub import snapshot_download
from transformers import AutoImageProcessor, AutoTokenizer, Qwen3_5ForConditionalGeneration
print("Python", sys.version.split()[0], "| torch", torch.__version__,
      "| CUDA build", torch.version.cuda, "| transformers", transformers.__version__)
PY
python -m text_ts.run --help
```

## 3. 获取九个数据集

九个域使用同一固定版本。目标列是 `OT`，搜索文本列是 `Final_Search_4`，时间列是 `date`。Public_Health 还需要 `YEAR` 和 `WEEK` 来区分跨年报告周。`--domain` 的大小写和下表一致。农业域的参数写作 `Agriculture`，上游**文件夹**拼作 `Algriculture`。[MM-TSFlib 官方数据快照](https://github.com/AdityaLab/MM-TSFlib/tree/e789ce78c9bafd8e3ba0d8850f9ad2becbe83548/data)

| `--domain` | 目标 | 原始行数 | 默认历史 → 预测 | `full` 训练 / 验证 / 测试窗口 |
|---|---|---:|---|---:|
| Agriculture | 美国零售肉鸡价格 | 496 | 8 → 6 个月 | 334 / 45 / 94 |
| Climate | 美国降水量 | 496 | 8 → 6 个月 | 334 / 45 / 94 |
| Economy | 美国贸易差额 | 423 | 8 → 6 个月 | 283 / 38 / 79 |
| Energy | 美国零售汽油价格 | 1,479 | 24 → 12 周 | 1,000 / 138 / 284 |
| Environment | 纽约 AQI | 11,102 | 96 → 48 天 | 7,628 / 1,064 / 2,173 |
| Public_Health | 美国流感样病例就诊占比 | 1,389 | 24 → 12 周 | 934 / 129 / 265 |
| Security | 美国 FEMA 补助 | 297 | 8 → 6 个月 | 194 / 26 / 54 |
| SocialGood | 美国未季调失业率 | 900 | 8 → 6 个月 | 611 / 85 / 173 |
| Traffic | 美国车辆行驶里程 | 531 | 8 → 6 个月 | 358 / 49 / 101 |

以下代码获取官方的 8 个 CSV 和 1 个 RAR，逐文件校验 SHA-256，再解出第九个 CSV。已存在且校验通过的源文件会直接复用。若只做第 5 节的 Economy 冒烟，先执行 `export TEXT_TS_ECONOMY_ONLY=1`；今后要跑九域时执行 `unset TEXT_TS_ECONOMY_ONLY`，再重跑本节。

```bash
(
  set -euo pipefail
  revision=e789ce78c9bafd8e3ba0d8850f9ad2becbe83548
  cd "$MMTS_DATA"
  while read -r checksum rel; do
    if [[ ${TEXT_TS_ECONOMY_ONLY:-0} == 1 && ${rel%%/*} != Economy ]]; then continue; fi
    mkdir -p "$(dirname "$rel")"
    if [[ -f "$rel" ]] && printf '%s  %s\n' "$checksum" "$rel" | sha256sum -c --status; then
      continue
    fi
    curl --fail --location --retry 3 --output "$rel.part" \
      "https://raw.githubusercontent.com/AdityaLab/MM-TSFlib/$revision/data/$rel"
    printf '%s  %s\n' "$checksum" "$rel.part" | sha256sum -c -
    mv "$rel.part" "$rel"
  done <<'FILES'
5282f65522dd454b60607cf953cb5d8032238b9c02693da88c9d1a94ee5fc028 Algriculture/US_RetailBroilerComposite_Month.csv
bc408ff580ad498385189af99f529ab70d605f76983908f92787f494fe718353 Climate/US_precipitation_month.csv
14f1500baa505ad40ec9389b3038cea8ac92de6177b8337cc0990786b63e30a8 Economy/US_TradeBalance_Month.csv
b52a39670b0c082b7df3e1d518a083180b061b3d59cb8e9c32a23de37533bbdc Energy/US_GasolinePrice_Week.csv
6d9e4dc5c2d7143d66f52267b2a19cfcd60fcb4cc8cff8b4f43c01351ffd7f77 Environment/NewYork_AQI_Day.rar
0b0e6170e14a021f28905b6ef1840c6e0605cafb81e1aace71a912b7e2d89930 Public_Health/US_FLURATIO_Week.csv
6eae9bea431b61c8e718135b28cb086bcfc0dccb54e77994ae29805989d677e2 Security/US_FEMAGrant_Month.csv
1d75dc22b739cb657e7af0d9b5f64c23313c9065ce76b79a7cccd5f85d5f92b8 SocialGood/Unadj_UnemploymentRate_ALL_processed.csv
0389d74a266626ab00e0c3ddc47d5810b58fe74d10726a50ec759df3f984e615 Traffic/US_VMT_Month.csv
FILES
  if [[ ${TEXT_TS_ECONOMY_ONLY:-0} == 1 ]]; then exit 0; fi
  aqi=Environment/NewYork_AQI_Day.csv
  sum=39227170fe0aa773a44643694b8eb55e1b4721949831d131c113d50b57ad3caa
  if [[ ! -f "$aqi" ]] || ! printf '%s  %s\n' "$sum" "$aqi" | sha256sum -c --status; then
    bsdtar -xOf Environment/NewYork_AQI_Day.rar NewYork_AQI_Day.csv > "$aqi.part"
    printf '%s  %s\n' "$sum" "$aqi.part" | sha256sum -c -
    mv "$aqi.part" "$aqi"
  fi
)
```

检查程序能否按正式协议读取外部 CSV。它会打印每域的训练、验证和测试窗口数。`full` 按时间顺序划分约 70% / 10% / 20%，标准化只使用训练段。加载器排序日期、修剪尾部缺失目标，并处理公共卫生的同日周记录。单域可显式传 `--history L --horizon H`。旧 AQI 子集使用 `--protocol aqi-pilot`，仅适用于 Environment 的 96→48。结果比较须使用同域同协议。

```bash
python - <<'PY'
import os
from pathlib import Path
from text_ts.data import DOMAINS, load
root = Path(os.environ["MMTS_DATA"])
domains = ["Economy"] if os.getenv("TEXT_TS_ECONOMY_ONLY") == "1" else DOMAINS
for name in domains:
    folder = root / ("Algriculture" if name == "Agriculture" else name)
    csv_files = [p for p in folder.glob("*.csv") if not p.name.startswith(".")]
    if len(csv_files) != 1:
        raise SystemExit(f"{folder}: expected one official CSV, found {csv_files}")
    series = load(csv_files[0], name)
    print(name, series.lookback, series.horizon, {k: len(v) for k, v in series.splits.items()})
PY
```

## 4. 选择 Qwen 快照

| 用途 | 模型 | 隐层维度 | 权重分片合计（十进制） |
|---|---|---:|---|
| 正式原文编码、教师 A/B、LoRA | Qwen3.5-9B | 4,096 | 4 片，约 19.31 GB |
| 验证真实多模态链路 | Qwen3.5-4B | 2,560 | 2 片，约 9.32 GB |
| 纯数值 E0 / iTransformer | 只读历史数值 | — | 无需下载 Qwen |

按要执行的路径下载。每个目录都要保留完整的权重分片、索引、配置、tokenizer、聊天模板和图像处理器。可在有网络的机器执行相同命令，再把整个目录复制到运行机的对应位置。代码从本地路径加载。磁盘中的权重大小仅代表分片体积，运行时还需要激活、图像张量和缓存空间。[9B 官方快照](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) · [4B 官方快照](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a)

**4B 冒烟**用下面这条命令准备：

```bash
python - <<'PY'
import os
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen3.5-4B", revision="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
                  local_dir=os.environ["SMOKE_MODEL"])
PY
```

**正式文本实验**用下面这条命令准备；同一份 9B 权重用于原文分支和教师：

```bash
python - <<'PY'
import os
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen3.5-9B", revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",
                  local_dir=os.environ["MODEL_DIR"])
PY
```

检查已准备的模型目录。下面以 4B 为例，检查正式模型时将参数换成 `"$MODEL_DIR" 4096`。此步骤不加载大模型权重。

```bash
python - "$SMOKE_MODEL" 2560 <<'PY'
import json, sys
from pathlib import Path
from transformers import AutoImageProcessor, AutoTokenizer
p, width = Path(sys.argv[1]), int(sys.argv[2])
cfg = json.loads((p / "config.json").read_text())
assert cfg["model_type"] == "qwen3_5" and cfg["text_config"]["hidden_size"] == width
shards = set(json.loads((p / "model.safetensors.index.json").read_text())["weight_map"].values())
assert shards and all((p / s).is_file() and (p / s).stat().st_size > 0 for s in shards)
expected = {2560: (2, 9_319_828_096), 4096: (4, 19_306_310_880)}
assert (len(shards), sum((p / s).stat().st_size for s in shards)) == expected[width], "incomplete snapshot"
tok = AutoTokenizer.from_pretrained(p, local_files_only=True)
assert tok.chat_template, "missing chat template"
AutoImageProcessor.from_pretrained(p, local_files_only=True, use_fast=False)
print(p.name, "hidden size", width, "weight shards", len(shards))
PY
```

## 5. 首次冒烟

准备完成后按需启动。下例在 CPU 运行，固定用 Economy 的真实小窗口。**仅验证安装和数值预测**可先运行 E0，跳过整个模型下载步骤：

```bash
python -u -m text_ts.run --experiment E0 --smoke --test --seeds 0 \
  --domain Economy --csv "$DATA_FILE" --out "$TEXT_TS_WORK/e0-smoke" --device cpu \
  2>&1 | tee "$TEXT_TS_WORK/logs/e0-smoke.log"
python -m text_ts.report --out "$TEXT_TS_WORK/e0-smoke" --smoke --split test
```

**检查文本、历史图、LoRA 和 checkpoint 重载**时运行完整 4B 冒烟。为 CPU 推理留足内存；CPU 使用 FP32，GPU 使用 BF16。若已按第 6 节选好卡，可把 `--device cpu` 改为 `--device cuda:0`。

```bash
python -u -m text_ts.smoke --domain Economy --csv "$DATA_FILE" \
  --model "$SMOKE_MODEL" --cache "$TEXT_TS_WORK/smoke-cache" \
  --out "$TEXT_TS_WORK/smoke-results" --device cpu \
  2>&1 | tee "$TEXT_TS_WORK/logs/qwen4b-smoke.log"
python -m text_ts.report --out "$TEXT_TS_WORK/smoke-results" --smoke --split test
```

当前套件成功的末行是 `PASS reload / missing text / paired summary; 35 cases`。每个配置每个切分取一个窗口，可训练配置只更新一个有效 batch。真实 4B 曾在 Economy 上跑通这 35 项和 3 个补充教师对照。结果写在 `--out/smoke/Economy/` 下。单独检查教师输出及 LoRA 梯度可查看 `python -m text_ts.check_teacher --help`，核对上游 SpecTF 数值核可查看 `python -m text_ts.check_spectrum --help`。

## 6. 正式实验和九域运行

先检查 GPU 上的任务与空闲显存，选择可用设备。程序通过 `cuda:0` 使用所选物理卡。`--micro 1` 是每次前向的窗口数，梯度累积后的有效 batch 默认 32。冻结和 LoRA 对照保持相同的预算。下载、训练、评测和汇总的命令各自独立。

```bash
nvidia-smi
nvidia-smi --query-gpu=index,name,memory.free,utilization.gpu --format=csv
read -rp "输入已检查的空闲 GPU 物理编号: " gpu_index
export CUDA_VISIBLE_DEVICES="${gpu_index:?select one GPU}"
python - <<'PY'
import torch
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "Check GPU, driver and BF16 support"
print(torch.cuda.get_device_name(0))
PY

budget=(--device cuda:0 --seeds 0 1 2 --batch 32 --micro 1)
run_args=(--model "$MODEL_DIR" --cache "$TEXT_TS_WORK/cache" --out "$TEXT_TS_WORK/results" "${budget[@]}")
one=(--domain Economy --csv "$DATA_FILE" "${run_args[@]}")
```

单域可先跑某个阶段。九域脚本依次调用同一个入口，自动选择各域 CSV 和默认 L/H。正式默认每组用种子 0、1、2，最多训练 50 轮，验证 MSE 连续 20 轮未改善时早停。第一轮同时需要 E0 和六组原文融合的验证分数。

```bash
# 一个域，六组原文融合
python -u -m text_ts.run "${one[@]}" --stage raw \
  2>&1 | tee -a "$TEXT_TS_WORK/logs/economy-raw.log"

# 九个域，先跑含 E0 的基线，再跑六组原文融合
bash scripts/nine_domains.sh "${run_args[@]}" --stage baselines \
  2>&1 | tee -a "$TEXT_TS_WORK/logs/nine-baselines.log"
bash scripts/nine_domains.sh "${run_args[@]}" --stage raw \
  2>&1 | tee -a "$TEXT_TS_WORK/logs/nine-raw.log"
```

| 目的 | 加在单域或九域命令后的参数 |
|---|---|
| E0、iTransformer、TaTS 式辅助变量、SpecTF 式文本 K/V 对照 | `--stage baselines`（含文本组，需 9B） |
| P 整窗聚合 / D 逐日期 / F 文本频谱 × Attn / Gate | `--stage raw` |
| F 方案的报告覆盖率对照 | `--experiment F-Attn --availability` |
| R0 及 R3、R4 的冻结 A/B | `--stage teacher --experiment D-Attn` |
| R1、R2 和仅教师 R4 | `--stage teacher-controls --experiment D-Attn --readout A` |
| R3、R4 的冻结 A 和 LoRA-A | `--stage lora --experiment D-Attn` |
| 教师开关 × 六项观测开关，以及数值对照 | `--stage stats --experiment D-Attn --route R3 --readout A` |
| TESS 式结构化语义、VoT 式独立轨迹与门控融合 | `--stage extensions --experiment D-Attn --route R3` |

原文分支逐日期编码历史窗内的搜索文本。每个日期取前 512 个 token，对最后一层隐状态求均值。教师分支每个预测窗口调用一次，R1 输入历史摘要，R2 增加历史图，R3 输入历史摘要和最后一个观测日期的搜索片段，R4 在 R3 上加入同一历史窗的图。A 取生成前输入末位隐状态，B 每窗生成一句后只重编码该句。

`D-Attn` 是命令示例，正式后续阶段按验证结果替换为入围架构。LoRA 训练语言自注意力的 Q/V 投影适配器（秩 8、alpha 16、dropout 0.05）。第三轮若固定已训练的教师，按域、按种子把相应 LoRA 运行的 `best.pt` 传给 `--fixed-adapter`，并用 `--seeds` 只指定该种子。`--stage single` 可单独组合模块，例如 `--experiment D-Gate --route R4 --readout B --teacher-only`。TaTS、SpecTF-text、TESS 和 VoT 的本仓库变体使用当前统一协议，旧实验的来源和可比条件见[实验协议](EXPERIMENT_PLAN.md)。

## 7. 去哪里看结果

每次运行打印其外部结果目录。正式路径为 `$TEXT_TS_WORK/results/formal/<domain>/<配置指纹>/`。`best.pt` 保存预测器及适用的 LoRA 参数，`result.json` 保存配置、种子、最佳 epoch 和指标，`val.npz` 含逐窗口 ID、标准化真值与预测。中断后可重跑原命令，已完成配置会复用 checkpoint，未保存的训练从头开始。锁定架构后，使用 `--stage single` 指定各个入选对照，并追加 `--test`，加载同配置的最佳 checkpoint 后生成 `test.npz`。同一 `--out` 内保持数据协议、代码、模型版本和训练预算一致，更换预算或代码后使用新的结果目录。

```bash
python -m text_ts.report --out "$TEXT_TS_WORK/results" --split val \
  > "$TEXT_TS_WORK/validation.csv"
```

`validation.csv` 给出各域各组的标准化 MSE/MAE；三种子齐全时还可看样本标准差。第四轮准备阶段只读取前三轮正式验证结果，下面的命令会输出候选状态。数据齐备后才创建决策文件。

```bash
python -m text_ts.final_plan --out "$TEXT_TS_WORK/results" \
  --save "$TEXT_TS_WORK/fourth-round-plan.json"
```

`waiting_for_validation` 表示仍缺正式验证证据。`reuse_validation` 表示已有完整对照可复用。`validate_one_candidate` 给出需单独验证的一组 `candidate.run_flags`。逐窗配对使用 `python -m text_ts.compare --candidate "$candidate_run" --reference "$reference_run" --split val`，其中两个变量分别是所选配置实际打印的运行目录，可各传多个域或种子的目录。选择器依据、比较对象与测试时点见[第四轮实验协议](EXPERIMENT_PLAN.md#6-第四轮--最终组合实验)。

**常见启动问题。** `No module named text_ts` 时检查当前目录和已激活的 Python；`Missing externally prepared CSV` 时对照第 3 节检查农业目录拼写和 AQI 解压位置；模型加载提示尺寸错误时核对正式 9B / 冒烟 4B 及各自的固定 revision；显存不足时先检查其他进程、所选 GPU 和微批量。`fast path is not available` 后若日志继续进入实验，表示 Qwen 正在使用 PyTorch 回退实现。
