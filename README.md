# Omni++

Omni++ 用 Qwen3-1.7B 理解文字、图像和语音。Qwen 负责生成文字，Bridge 把 Qwen 的隐藏表示传给 Talker，Talker 生成 Mimi 声码。推理时由 Mimi 把声码还原为波形。两种 Bridge 的监督训练对照，以及后续 GRPO 的数据、奖励和验收步骤，见 [Omni++ 项目方案](docs/Omni++项目方案.md)。

## 环境与权重

项目使用 Python 3.12。开发、媒体输入和语音编码需要以下依赖。

```bash
uv sync --extra dev --extra media --extra encoders
source .venv/bin/activate
```

默认从 `~/projects/data` 加载权重。Qwen 目录包含其原生 Tokenizer 和聊天模板。

```text
projects/
├── data/
│   ├── Qwen3-1.7B/
│   └── Omni++/model/
│       ├── SenseVoiceSmall/
│       ├── siglip2-base-p32-256-ve/
│       └── mimi/
└── personal/
    └── Omni++/
```

| 环境变量 | 用途 |
|---|---|
| `OMNIPLUS_QWEN_DIR` | 指定 Qwen 权重目录 |
| `OMNIPLUS_MEDIA_ROOT` | 指定包含 `model/` 的媒体资产根目录 |
| `OMNIPLUS_WORKSPACE` | 指定缓存和运行结果目录，默认是系统临时目录下的 `omniplus/` |

模型来源、版本和关键文件摘要记录在 [权重清单](configs/assets_v2.yaml)。模型、Tokenizer、数据和 checkpoint 都存放在外部路径。长期训练可将工作区设到外部持久化磁盘。

## 输出文字和语音

可先用外部目录中已有的 Qwen 权重验证文字输出。

```bash
python -m omni --qwen-only --prompt '法国的首都是哪里？'
```

运行完整的 Omni++ 模型时，传入基于 Qwen3-1.7B 的训练 checkpoint 或 `adapter.pt`。根据权重已经训练和验收的能力，传入图片、语音或文字。`--speak` 请求额外输出语音。

```bash
python -m omni --checkpoint /path/to/adapter.pt \
  --image /path/to/picture.jpg --prompt '请描述这张图。'

python -m omni --checkpoint /path/to/adapter.pt \
  --audio /path/to/question.wav --prompt '请回答录音里的问题。' --speak

python -m omni --checkpoint /path/to/adapter.pt \
  --prompt '请读出这句话：今天天气很好。' --speak
```

默认使用 CPU。加上 `--device cuda` 或 `--device mps` 可选择对应设备。可用 `--max-new-tokens` 调整生成预算。命令输出文字并打印保存目录。目录位于临时工作区的 `inference/`，包含 `response.txt`，有完整语音帧时另写 `response.wav`。`--output-dir` 可以指定一个新目录。

## 训练、评估与复现

配置在 [configs/stages](configs/stages)。同一个已审计 JSONL 可以供两种 Bridge 共用，每条记录填写任务、输入、答案、数据来源和划分，并通过路径引用需要的媒体。具体字段及任务需要的媒体见 [清单解析](omni/data/sft_sources.py)。配置里的样本数与步数是起步值。正式实验在独立 YAML 中固定数据和预算。

```bash
python scripts/run_experiment.py prepare --config configs/stages/t2a-fixed.yaml \
  --manifest /path/to/audited.jsonl

python scripts/run_experiment.py train --config configs/stages/t2a-fixed.yaml \
  --manifest /path/to/audited.jsonl

python scripts/run_experiment.py demo --config configs/stages/t2a-fixed.yaml \
  --manifest /path/to/audited.jsonl --resume /path/to/step-000010.pt

python scripts/run_experiment.py --help
```

- **组装共同起点。** 建立外部派生 YAML，让 `extends` 指向 [assemble-b0.yaml](configs/stages/assemble-b0.yaml) 的绝对路径。在 `model.initialization` 填入朗读、Audio Projector 和 Vision Projector 的完整 checkpoint。用这一份 YAML 和 JSONL 先执行 `prepare`，再执行下方命令。
- **训练两种 Bridge。** 分别继承 [t2a-fixed.yaml](configs/stages/t2a-fixed.yaml) 和 [t2a-weighted.yaml](configs/stages/t2a-weighted.yaml)，为两份配置填写相同的 `model.initialization.bridge_base_checkpoint`、`bridge_base_manifest`、`bridge_base_lineage`，对应 B0 导出的三个文件。使用同一 JSONL 和预算运行 `train`。批量语音评估还需要设置 `evaluation.benchmark` 的划分及样本数，并通过 `evaluation.asr_dir` 指定 ASR 模型目录。组装好的 B0 用作初始化，`resume` 用于接着训练已有的本阶段 checkpoint。
- **从选中的 SFT 做 GRPO。** 按 [grpo-audio.yaml](configs/stages/grpo-audio.yaml) 建立外部配置，保持该 SFT 的模型和 LoRA 配置。复用相同数据设置下的缓存，新增数据用同数据设置的 SFT 配置执行 `prepare`。为 `grpo.policy` 填入选中的 checkpoint、该次运行的 `manifest.json` 和来源文件。来源文件沿用 B0 的 `lineage.json` 内容，并以选中 checkpoint 的 SHA-256 为键，补入 `checkpoint` 和 `cache_manifest` 两个绝对路径。先跑 `grpo-smoke`，用 `grpo-evaluate --baseline` 测初始策略，再用 `grpo-evaluate --resume <RL checkpoint>` 测更新后的策略。

```bash
python scripts/assemble_baseline.py --config /path/to/b0.yaml \
  --manifest /path/to/audited.jsonl --output-dir "$OMNIPLUS_WORKSPACE/runs/b0"
```

以上组装命令假定 `OMNIPLUS_WORKSPACE` 已设到仓库外。来源文件若搬迁，可重复传入 `--source <checkpoint> <cache manifest>`。继续旧云实验时使用原训练环境和配置。兼容的旧权重可单独用 `python -m omni --checkpoint` 做生成对照。

| 路径 | 内容 |
|---|---|
| `omni/models/` | Thinker 接口、Projector、Bridge、Talker |
| `omni/data/` | 数据清单、媒体特征、声码和训练批次 |
| `omni/training/` | SFT、Bridge 热启动、GRPO 与 checkpoint |
| `omni/inference/` | 推理命令、声码解码与流式波形 |
| `experiments/` | 经核验后可提交的小型结果摘要 |
| `$OMNIPLUS_WORKSPACE` | 训练缓存、完整 checkpoint、日志、图片和音频输出 |

开发验证使用 `python -m pytest -q`、`ruff check omni scripts tests` 和 `ruff format --check omni scripts tests`。本地端到端的运行范围与结果见 [实验摘要](experiments/local/end-to-end.json)。
