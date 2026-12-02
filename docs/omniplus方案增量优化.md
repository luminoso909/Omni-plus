# Omni++ 项目方案：增量优化 Prompt

> 日期：2026-11-27｜v2（G6 实验范围与算力预算更新）
> 基准文档：《Omni++项目方案(1).md》（本次上传的最新版）
> 增量依据：此前 T24–T39 的学习讨论及 `OmniPlus_QA_20261125.md`；本版仅进一步落实用户明确选定的 G6 四组对照、统一评分器和 GPU 预算策略。
> 用途：直接交给 Codex，优化现有项目方案文档；**不是立即执行训练或修改代码的指令**。

## 0. 更新任务与约束

请读取仓库中当前的《Omni++ 项目方案》，结合以下增量内容，更新原文档对应章节。采用简洁的表格、分条要点、必要的公式和小型流程图；保留原有章节结构、既有阶段编号、数据来源、权重路径、已验证结果及代码链接。

- 只添加尚未明确的设计依据、工程契约、候选实验与验收规范。已经存在的内容合并去重，不另造一套训练路线。
- 严格区分 **现行方案、已完成工程验证、待验证候选、后续可选扩展**。没有证据的能力与性能不得写成已实现或已提升。
- 本次只优化方案文档。需要确认工程细节时，阅读实际源码、配置和测试；不得仅凭旧版 MiniMind-O 或教学示例断言新版实现相同。发现不一致时列出差异与待决策项，不擅自修改训练代码、配置、权重或数据集，不启动云端训练。
- 引用文末论文、官方仓库时核对原文及相关代码版本，标明其与本项目的区别。它们是设计参考，不是 Omni++ 已经取得收益的证据。

## 1. 增量总览：相较现行方案新增什么？

| 优先级 | 新增或需要补强的内容 | 当前文档已包含 | 建议更新位置 |
|---|---|---|---|
| P0 | ASR 评分器选型、真实语音校准、独立评测器 | SenseVoice 回转写及 CER 奖励；尚未明确选型和独立评分流程 | 四.5、五 G6/G7 |
| P0 | 锁定 G6 四组正式对照：SFT baseline、R1（CER）、R2（CER+Completion）、R3（CER+ASR NLL） | CER + 0.1 × Completion；自然度单独评测 | 四.3–5、五 G6/G7 |
| P0 | G6 算力预算、显存优化与单/双卡选择 | 尚未确定真实训练规模和 GPU 资源 | 五 G6 |
| P0 | Audio GRPO 动作 Mask、概率重算、归约及异常处理的明确契约 | 8 路联合概率、采样参数及全同分处理 | 四.4 |
| P1 | 多任务 SFT 的任务抽样、Batch 路由、Loss 与梯度契约 | 按需混合 SFT、JSONL、QA:T2A=2:1 候选 | 二.2、四.2 |
| P1 | Q/V LoRA 的依据、具体挂载和备选消融 | q_proj/v_proj、r=4、alpha=8 | 二.1、四.2 |
| P1 | 音频 GRPO 的可信对照、评分器偏差与失败诊断 | SFT vs RL、能力保留、CER/WER 等指标 | 四.5、五 G6/G7 |
| P2 | 模型与数据的关键形状、Step/Frame 边界、双路生成时序 | 总体架构与简要标签说明 | 二.1–2（简短补充） |
| P2 | MiniMind-O、LLaVA、Qwen2.5-Omni、TTS-GRPO 等研究依据 | 无独立的设计依据小节 | 相关小节末尾或文末 |

**本轮最大的实质性新增是 G6 的评分体系：先验证 ASR 是否可靠，再研究奖励函数本身，而不只是实现 GRPO。**

## 2. 保持现行主线不变

| 阶段 | 保留的决定 |
|---|---|
| G4-B | 先比较已有 10k/30k 语音 checkpoint；验证损失不能代替生成试听和实际 CER/WER |
| G4-C | 在同一冻结 Qwen3-1.7B 上，分别训练 Audio Projector 与 Vision Projector |
| G4-D | 组装通过验收的语音模块和两路投影，形成 B0；新增参数更新数为 0，不重新引入强制四任务混合 SFT |
| G5 | 同一 B0 分叉 Fixed（Block 13）和 Weighted（Block 13、27），同数据、预算、冻结范围；首轮英语 T2A、LoRA 关闭 |
| G6 | 从选定的同一 B1 或 B2 SFT checkpoint 独立分出 SFT baseline、R1、R2、R3；三组 Audio GRPO 各自训练，不串联继承。冻结 Qwen 主权重、LoRA、输入投影及外部媒体模型，只更新音频生成侧 |
| G7 | 统一评测、能力保留检查与可复现 Demo；没有通过 QA A2A 训练和评测前，不声称已经实现可靠的语音问答 |

- 保留原文档中的 G6 起始候选参数（G=4、每次 1 个 prompt、每组一次更新、temperature=1、top_k=0、top_p=1、128 决策步、clip=0.2、KL beta=0.01、LR=1e-5）。本次讨论没有通过实际实验改变这些参数。
- **正式 G6 范围已确定：SFT baseline（无 RL）、R1=GRPO+CER、R2=GRPO+CER+Completion、R3=GRPO+CER+ASR NLL。** 原先称为 R0 的 CER+Completion 配方统一改称 R2。WER 保留为评测指标，不新增 WER、自然度、Joint RL 等正式训练分支。NLL 的实现、组合尺度与具体评分器仍待校准，不擅自锁定。
- 不改变预训练权重、Talker 宽度/层数、Bridge 基线、数据划分或 LoRA 的现行默认配置。

## 3. 模型和数据接口：补充必要的工程契约

建议在模型架构章节增加一张小表，避免把声学帧轴与模型生成轴混用。

| 对象 | 概念形状 | 说明 |
|---|---|---|
| SigLIP2 视觉特征 | `[B,64,768]` | PNG/JPEG 解码与 Image Processor 后，进入冻结 Vision Encoder；投影至 2048 维 |
| SenseVoice 输入语音特征 | `[B,L_a,512]` | WAV 重采样与 Fbank/LFR 前端后，由冻结 Encoder 提取；投影至 2048 维 |
| Thinker 输入与隐藏状态 | `[B,T,2048]` | 文本及媒体占位符替换后的统一序列；默认原生 Qwen 的 causal mask，若有自定义以源码为准 |
| Bridge 输出 | `[B,T,768]` | 从指定的 Thinker 隐藏层分叉，而不是接收已经采样的文本 ID 或 LM Head logits |
| Mimi 原始声码 | `[B,8,F]` | 每个真实声学帧的 8 个码本索引，正常值 0–2047；F 是声学帧数 |
| 历史 Audio IDs / Audio Labels | `[B,8,T]` | Delay/PAD/STOP 后按生成步对齐；输入是历史，标签是预测目标 |
| Text / Audio Logits | `[B,T,V_text]` / `[B,8,T,2112]` | 两个输出分支的候选分数；音频实际存储可能为八个张量而非 stack 后的四维张量 |

- 说明 **Mimi Encoder/Decoder 不负责 Omni 的 Delay Pattern 与特殊声码 PAD/STOP**；训练对齐与推理逆变换由数据和生成调度实现。解码前收齐同一帧的 8 路合法码本值，不能把不同步的 8 个 ID 直接视作一个声学帧。
- 将原文「Bridge 位于文字输出之后」改为准确表述：Bridge 和 LM Head 是从 Thinker 隐藏状态分出的不同支路，Bridge 不接收 LM Head 采样结果作为其直接输入。实际文字/声码生成时序及缓存位置以新版源码核对为准。
- Teacher forcing 先构造统一序列再进行一次 next-token shift。若完整长度记作 L，外部移位的最终输入长度是 T=L-1；如果训练器或模型内部移位，则不要再移一次。长度取决于文本、媒体占位、声码起点、Delay、STOP 和 batch padding。固定或动态 padding 以新版 Collator 为准。
- 音频轨道 PAD 不代表该整列无效：文本已 EOS、音频仍继续生成时，不能简单用文本 PAD 屏蔽所有计算。检查 attention mask、监督 mask、GRPO action mask 的职责差异。
- 不将旧 MiniMind-O 的 Shared Embedding/Head、Adapter 中间维度、融合标量、初始化等未经新版源码核实的细节写成现行架构。若需补充，检查 `omni/models/bridge.py`、`omni/models/talker/model_talker.py`、`omni/models/model_omni_v2.py`。

## 4. 多任务 SFT：从「数据混合」补充到「任务抽样与监督」

### 4.1 推荐的数据组织方式

| 组织方式 | 具体做法 | 本项目定位 |
|---|---|---|
| 分阶段 SFT | 每阶段只训练一种任务/一组模块 | 保留 G4-B、G4-C 当前方法 |
| 交替单任务 Batch | 每个 batch 属于一种任务，训练器按比例选择数据池，共用模型和优化器 | 后续按需混合 SFT 的优先候选 |
| 混合 Batch | 同一 batch 包含多种任务样本，Collator 保留媒体索引与监督 mask | 可选工程扩展，不是当前必须项 |

- `task` 是数据/采样器的元数据，可以用于选择数据、构造标签与确定训练配方，不一定需要额外编码成 Transformer token。自然语言指令告诉模型做转写、朗读、描述或回答；推理时由任务指令与输出接口决定行为，不能依赖训练 labels。
- 统一 JSONL 中保留 `task`、prompt、answer、可选媒体与目标录音，以及原有来源/版本/split/hash；具体字段以仓库格式为准。不要将无关的 ASR/TTS 录音随机配对成 QA A2A。
- 同一任务 batch 交替示例：A2A、A2A、T2A、A2A、A2A、T2A……即 QA:T2A=2:1 的候选。记录实际采样数量、有效文本/音频 token 数和更新数。比例不是梯度比例，也不是 loss 权重。
- 只有出现能力退化或明确的 QA 研究目标时才扩展混合 SFT；若所有语言侧和输入投影均冻结，增加 A2T/I2T 样本不能通过 Text CE 更新 Bridge/Talker。

### 4.2 统一 SFT Loss 和参数更新

| 任务 | 有效监督 | 主要可训练模块（视阶段冻结配置而定） |
|---|---|---|
| T2A | Text CE、Audio CE | Bridge、Talker、音频 Embedding/Heads；可选 LoRA |
| A2T | Text CE；Audio Labels 无效 | Audio Projector；可选 LoRA |
| I2T | Text CE；Audio Labels 无效 | Vision Projector；可选 LoRA |
| QA A2A | Text CE、Audio CE | Audio Projector、Bridge、Talker、音频 Embedding/Heads；可选 LoRA |

- Dense SFT 的主要目标为 `L = L_text + lambda_audio * L_audio`，其中两个 CE 仅统计有效标签；不需要额外的 Image Loss。STOP 属于音频分类词表的一项，可加权但不是天然独立 Loss。
- 无目标录音的 A2T/I2T 可使用音频 PAD 输入和全 `-100` 音频标签，或跳过无用生成分支。整个 batch 没有有效音频目标时，安全跳过 Audio CE 或置零，防止全 ignore 的 mean CE 为 NaN。
- 明确项目实际采用哪一种音频 CE 归约：全部有效 token 平均、先逐码本平均再平均，还是其他归约；记录 lambda_audio、STOP 权重及归一化分母。原版 MiniMind-O 的 STOP 加权（10 倍）只能作为参考，不能未经核对写成新版配置。
- 冻结参数不等于阻断计算图。需要训练 Projector 时，不能把整个 Qwen forward 放在 `no_grad` 中。纯 T2A 中如果语言侧冻结且无可训练的上游输入模块，Text Loss 可以监控，但不更新 Bridge/Talker。检查实际 optimizer 参数、无监督分支的梯度与权重变化。
- 对照候选：纯 QA SFT vs QA+T2A 混合 SFT，从相同 checkpoint 开始，先匹配总更新预算并报告 QA 曝光量差异；资源允许再匹配 QA 曝光量，检查朗读能力保留与问答效果。

## 5. LoRA：明确为什么先选 Q/V

| 方案 | 目标模块 | 研究定位 |
|---|---|---|
| L0 | 不启用 LoRA | 现行 G5/G6 基线 |
| L1 | `q_proj`, `v_proj`，r=4，alpha=8 | 既定低成本候选 |
| L2 | `q_proj`, `k_proj`, `v_proj`, `o_proj` | 语言侧确有适配需求时的扩展对照 |
| L3 | Attention + FFN 的 Linear | 可选更全面适配，暂不加入首轮 |

- 每个被选中的 Linear 各有独立 A/B；形状分别为 `[r,d_in]`、`[d_out,r]`，不跨层共享；运行时用 `W0(x) + (alpha/r)*B(A(x))`，无需显式生成完整 BA。
- 若 28 个 Block 的 Q/V 全部挂载，共 56 组适配器。实际目标层和可训练参数量从模型与配置统计，不以假定维度代替。
- r 决定低秩更新的表达能力，alpha/r 为标准 LoRA 的缩放；Q/V 起点有原始 LoRA 论文 §7.1 Table 5 的依据，但不能证明对本项目最优。比较 Q/V、QKVO、FFN 时应披露或匹配参数预算、训练步数、rank 与缩放。
- 首轮固定/加权 Bridge 对照关闭 LoRA；首轮 Audio GRPO 冻结 LoRA，不将 LoRA 扩展实验变成新的必做阶段。

## 6. G6 核心新增：ASR 评分器与独立评测器

### 6.1 奖励计算流水线

```text
同一 T2A Prompt -> 4 条 Rollout（实际采样的声码、文本与 old logprobs）
    -> Delay 逆变换 / 有效帧检查 -> 冻结 Mimi Decoder -> 24 kHz WAV
    -> 按 ASR 要求重采样 -> 完整 ASR 模型（含转写输出头，不只是 Encoder）
    -> 生成语音的转写文字 -> 统一规范化 -> 与可信参考文字计算 CER/WER
    -> 根据 R1/R2/R3 配方计算对应奖励（R3 额外计算参考文本 NLL）
    -> 每条轨迹的标量 Reward -> Group Advantage
```

- ASR/Mimi 奖励路径不参与反传，GRPO 梯度来自策略动作 logprob。普通 ASR 转写不得把参考句作为转写提示来诱导补全；参考文本 NLL 是单独定义的条件概率评分。
- 固定英语语言设置、解码策略、大小写/标点/空白及数字等口语规范化规则。保留原始与规范化文本、WAV 和各项评分。
- 首轮任务是指定文字朗读，参考答案已知，不需要额外引入 4B/8B 通用 LLM 做语义判分。若以后转为开放式 QA，再独立研究文本正确性判分。
- ASR 的误识别、语言先验自动补词可能造成错误奖励；不能把同一个 ASR 上的 WER 降低直接当作真实语音质量提升。

### 6.2 评分器候选

| 候选 | 用途 | 优先级与限制 |
|---|---|---|
| SenseVoiceSmall（已有） | CER 评分器校准基线 | 不默认其对合成语音准确；如选为三组共同评分器，R3 必须实现并验证参考序列 CTC NLL |
| Qwen3-ASR-0.6B | 候选训练评分器 | 和 SenseVoice 在同一批音频上比较准确率、排名一致性与成本 |
| Qwen3-ASR-1.7B | 可选更高成本候选 | 仅当 0.6B / SenseVoice 不可靠且算力允许时尝试 |
| Whisper large-v3-turbo | 统一训练评分器的优先候选（兼顾 CER 与自回归参考文本 NLL）；也可作为独立评测器 | 必须验证实际转写、teacher-forcing NLL 与成本；若作为训练评分器，改用另一 ASR 做独立评测 |
| 通用 4B/8B 音频模型 | 后续开放语音问答、语义评分 | 当前不需要；普通文本 LLM 不能直接识别 WAV |

**统一训练评分器，并与独立评测器分离。** 在正式 R1/R2/R3 前确定一个经校准、同时支持 CER 和可验证参考文本 NLL 的冻结 ASR（优先检查 Whisper large-v3-turbo 的实现与成本；并非已选定）。三组共享同一模型版本、转写解码设置、文本规范化及失败处理，避免把 ASR 更换的影响误归于 Reward。另一个未参与训练的 ASR 与人工盲听仅用于留出评测。不要盲目在单卡上同时加载所有候选模型；先 profile 显存、吞吐和每组评分耗时，按需批量或分阶段评分。

### 6.3 正式 RL 前的评分器验收（建议新增 G6 前置小实验）

| 样本集合（建议规模，可按成本调整） | 目的 | 记录 |
|---|---|---|
| 约 100 条真实 LJSpeech 录音 | 测量 ASR 自身识别误差 | 参考文字、各 ASR 转写及 CER/WER |
| 同批录音的 Mimi encode→decode 重建 | 区分 Codec 重建影响与 Talker 生成问题 | codec-only 音频及评分差 |
| 约 100 条当前 SFT 生成语音 | 评估真实 Rollout 分布下评分可靠性 | 人工转写/听辨子集、模型间分数和排序一致性 |
| 人工确认的漏词、重复、截断、空音频等失败样本 | 检查评分是否能区分有意义的质量差异 | 失败类别、原始/规范化转写、奖励分项 |

- 使用训练/验证来源中的校准集选评分器；最终测试集锁定，不用于调参或选奖励。SFT 合成语音的人工转写用于区分实际发音错误与 ASR 错误。
- 同组 4 条候选的得分差、同分率/零优势比例、ASR 分歧、评分耗时/显存应作为验收信号。同时验证参考文本 NLL 对相同 CER 样本的区分度、长度归一化和数值稳定性。如果差异主要是识别噪声或所有候选均不可懂，不扩大训练。
- 同一套标准评测 SFT、Fixed/Weighted 和 GRPO；保留独立 ASR/盲听结果，避免只优化训练评分器的偏好。

## 7. Reward 方案与消融矩阵

### 7.1 正式 G6 实验矩阵（用户已明确，替代旧 R0 与候选消融清单）

设 `R_CER = max(0, 1-CER)`；`C = (文本正常结束指示 + 音频正常结束且有有效帧指示)/2`；`R_NLL` 为由冻结 ASR 的参考文本 NLL 转换得到的细粒度奖励。空音频的内容分为 0。

| 编号 | 训练方式 | 奖励定义 | 研究问题 |
|---|---|---|---|
| SFT baseline | 不做 RL，直接保留选定 SFT 权重 | 无 RL 奖励 | 原始生成质量及能力基线 |
| R1 | Audio GRPO | `R_CER` | 基础 CER 奖励是否提升朗读忠实度？ |
| R2 | Audio GRPO | `R_CER + 0.1*C` | 结束完整性奖励能否减少提前停止、截断等异常？ |
| R3 | Audio GRPO | `R_CER + ASR NLL 奖励项`（组合方式及权重校准后锁定） | NLL 能否提供 CER 无法区分的细粒度信号，减少组内同分、改善可懂度？ |

```text
G5 选定的 SFT checkpoint（B1 或 B2）
    ├── SFT baseline：保持原权重，直接评测
    ├── R1：独立 Audio GRPO + CER
    ├── R2：独立 Audio GRPO + CER + Completion
    └── R3：独立 Audio GRPO + CER + NLL（不加入 Completion 奖励）
                           ↓
                  G7 同一锁定测试集评测
```

- **三组 RL 独立启动**：不得将 R1 的结果继续训练成 R2，再继续训练成 R3。每组重建优化器与训练状态，Reference 固定为同一初始 SFT，Old 使用本轮实际采样策略。SFT baseline 不进行任何额外参数更新。
- 三组共用相同训练数据、训练评分器与 CER 定义、提示顺序（尽量使用相同种子）、Group Size、生成预算、采样策略、可训练参数范围、优化器及更新预算。仅改变额外奖励项；允许策略更新后采样轨迹自然不同，不强求生成相同音频。
- R1 vs SFT baseline 衡量 RL 后训练整体收益；R2 vs R1 衡量 Completion 的额外作用；R3 vs R1 衡量 NLL 的额外作用。R2 vs R3 是两种额外奖励的方案比较，而不是单一因素消融。
- WER 继续作为英语评测指标，与 CER、词/字符删除和插入、重复、截断、空音频、正常 STOP 等一起报告；**不新增 WER 奖励训练组、自然度奖励训练组、平滑奖励训练组或 Joint GRPO 训练组**。UTMOS 或盲听仍可作为不参与训练的评测。
- 统一定义空音频、解码失败、非有限波形、异常终止和达到生成上限的记分与记录规则。R2 依现行公式可能在空音频且文本正常结束时获得少量 Completion 分；应明确记录并检查奖励投机。R3 对无有效波形或 NLL 计算失败的处理必须在正式训练前锁定，不能出现 NaN 或异常高分。不要无记录地改变各组共同的失败规则。
- 每条轨迹保存参考文字、转写、CER/WER、各分项奖励、停止方式、有效声学帧数、生成长度、失败类别。CER/NLL 是代理信号，不能直接等同于自然度、音色或情感质量。

### 7.2 重点进阶方向：ASR NLL

参考 LLM-TTS-GRPO 论文的思路，用冻结 ASR 对**真实参考文本**计算条件负对数似然，而非仅对 ASR 自己生成的文字统计置信度。两个 CER 均为 0 的语音仍可能具有不同参考文本概率，提供更细粒度的相对优势。

论文参考形式（引用前核对原文定义与归一化；不是本项目已经锁定的 R3 实现）：

- `R_CER = 1 - tanh(alpha_c * CER)`
- `R_NLL = exp(-NLL / alpha_n)`
- 以加权调和平均合并两项：`R = (lambda_c + lambda_n) / (lambda_c/R_CER + lambda_n/R_NLL)`。

**R3 的推荐工程起点（待校准）**：令 `nll = -sum(log p_ASR(y_j | y_<j, WAV)) / N_valid`，`R_NLL = exp(-nll/tau)`，尝试 `R3 = R_CER + lambda_nll * R_NLL`，以保留与 R1/R2 相同的 CER 内容分并隔离新增奖励项。`tau > 0`、`lambda_nll`、有效 token 范围、EOS 处理及失败策略均需在校准/验证集上确认并预先冻结；不指定未经实测的权重，不把论文的具体组合形式冒充本项目已实现的公式。

工程要求：

- 若采用 Whisper 等自回归 encoder-decoder ASR，可研究 teacher-forcing 参考 token NLL；明确语言/任务前缀、有效 token mask 和长度归一化，不把较长句子天然更大的 NLL 当作质量差。
- SenseVoice 为 CTC 型 ASR，不能直接套用自回归 decoder 的 NLL 公式；需要另外定义参考序列 CTC likelihood、对齐和长度归约。
- 先看真实同分率、奖励排序与人工听辨，验证 R3 的新增分项确实提供可用信号。三组正式实验使用同一个经验证的 ASR；如果该评分器不能可靠提供 NLL，先解决接口与定义，不直接换评分器跑 R3 并宣称纯奖励消融。
- NLL 仍是 ASR 的代理信号，不是语音自然度真值。R3 是已确定的正式研究分支，但其具体 NLL 计算与奖励组合参数尚未确定。

## 8. GRPO 特有的实现核验：不重复通用 RL 教程

现有文档已经具备基本 GRPO 数学和超参数，重点补足以下契约，并对照 `grpo_rollout.py`、`grpo.py`、`grpo_rewards.py` 检查。

| 核验项 | 需要明确的规则 |
|---|---|
| 联合动作 | 对同一生成步实际采样的声码 logprob 求和，不除以 8；条件独立采样时对应概率乘积 |
| 动作 Mask | 自主采样的合法声码、STOP 计入；强制 PAD、强制停止、prompt、未来未采样动作不计入；不要把一个生成步等同于一个真实声学帧 |
| 概率一致性 | old/current/reference 使用同一轨迹历史、正确的 next-token 位置及相同合法动作支持、温度；首轮维持无 top-k/p 截断 |
| 数值安全 | 防止 `0 * (-inf)`、全非法 logits 的 softmax、全无有效动作的归约；先选择/屏蔽有效项，不把无意义概率参与损失 |
| Loss 归约 | 一条轨迹共享一个组内 Advantage；明确按有效决策步平均再组内平均的实现、无有效步如何处理；不擅自混用逐码本、逐步与全轨迹 ratio |
| Old 与 Reference | Old 是本轮采样时策略，Reference 是 G6 开始的固定 SFT；核验 KL 定义及估计器，不直接把任意 logprob 差均值当作严格 KL |
| 单次更新 | 每组只更新一次时，更新前 current=old、ratio=1、clip 通常不生效，但策略梯度仍可非零；如探索多次更新需作为单独实验 |
| 生成预算 | 128 决策步是工程起点，先核验长句、8 路 Delay 和 STOP 能否容纳；分别统计真正停止与达到上限 |

- 当前 Audio 模式允许冻结 Thinker 生成不同文本条件，音频侧仅用有效声码动作优化；不要把冻结参数等同于冻结文字采样结果。
- 朗读的目标文字本来就可以包含在任务指令中；仅用于评分的额外参考字段不应作为隐藏输入泄漏。
- 如果要严格隔离 Talker 的改进，可以额外设计相同文本条件的控制实验，但不是现行联合生成调度的默认替换。

## 8.1 G6 显存、GPU 与费用预算（新增执行前置要求）

三组 RL 是三次独立实验，不要求同时常驻三套模型；单次显存峰值由当前策略、Reference、Rollout/KV Cache、训练激活、优化器与评分器决定。三组主要增加累计耗时和费用，而不是将峰值显存乘三。

| 资源选择 | 使用条件 | 决策 |
|---|---|---|
| 现有 vGPU-32G 单卡 | 真实 Rollout、ASR/NLL、重算 logprob 与更新都能稳定运行 | 首选工程测试；实测型号、有效显存、速度、当前租价，不假定其为原生 32GB RTX 4090 |
| RTX 5090 32GB 单卡 | vGPU 吞吐或可用性不足，且实测每 Group 成本更合适 | 正式实验候选，优先单卡，不强制升级 |
| 双 RTX 5090 32GB | 确有并行实验的时间需求，或有实测支持的明确模型分工 | 可分别运行独立 RL 实验；不默认增加 DDP/ZeRO，不把两张 32GB 当成一张 64GB，不默认双卡更省钱 |

- G6 保持 Group Size=4；若显存紧张，先逐条或小批次 Rollout，完成整个 Group 的奖励和 Advantage 计算后，再以 microbatch=1 重算策略概率并累积梯度，最后一次 optimizer step。归约权重须与整组目标一致，不因 microbatch 改变有效决策步/轨迹的损失权重。
- 冻结 Qwen 主权重与外部 Encoder/Codec；不加载无关 T2A 模态分支；Rollout、Reference、Mimi、ASR 奖励计算使用无梯度模式；当前策略的有效音频 logprob 重算须保留需要的梯度。BF16 在实际硬件与实现支持下使用。
- Old 仅保存实际采样的 logprob，不额外常驻第三份完整策略；Reference 与 Current 可在工程可行且验证一致性时共享冻结的 Qwen，分别保存各自音频生成侧权重。避免为节省显存错误复用可训练参数或 Reference 缓存。R3 可在同一个 ASR 中完成 CER 转写和参考 NLL 评分，不必额外加载 4B/8B 奖励模型。
- 首先对 R1、R2、R3 各做约 20–50 个 Group 的小规模真实性能测试（规模可依实际成本调整）。分别记录 Rollout、Mimi 解码、ASR 转写、NLL、Reference/Current logprob 重算、Backward/Optimizer 的耗时，以及各阶段峰值显存、是否 OOM、有效更新数和每 Group 生成长度。R3 单独计时，不假定三组等耗时。
- 正式预算以每组 500–1000 Group 作为初步候选区间，**不是已经批准的固定步数或足够收敛的保证**。依据实测吞吐、同分率、有效更新率、验证集趋势及费用上限确定三组共同的正式 Group/更新预算；不在文档更新时自动启动训练。

| 预算量 | 计算方法 |
|---|---|
| 每组 Rollout 数 | `G * 4`（G 为该组训练 Group 数） |
| 三组 Rollout 数 | `12 * G`（三组预算相同且每组均采样 4 条时） |
| 三组累计单卡小时 | `G * (t_R1 + t_R2 + t_R3) / 3600`（各 t 为实测秒/Group） |
| 预计租卡费 | 各次实验的 GPU 占用小时 × 对应实际每小时租价，再求和；另列校准、评测、下载和调试开销 |

例如每组 1000 Group、每 Group 平均 30 秒时，三组共 12,000 条 Rollout、累计单卡约 25 小时。该数值只是预算示例，实际耗时与价格必须从当前实例及实测取得，不视为正式训练承诺。

## 9. 实验优先级与最终验收

| 顺序 | 实验 | 核心对照与决策 |
|---|---|---|
| 1 | G4-B 语音验收 | 先确定真实可懂的 SFT 起点，不因低 validation loss 自动选定权重 |
| 2 | ASR 校准 | SenseVoice vs Qwen3-ASR-0.6B 等候选，选训练评分器；锁定独立评测器 |
| 3 | G5 Bridge 对照 | B1 vs B2，沿用已有控制变量规则，选出 G6 起点 |
| 4 | G6 小规模真实 Rollout | 检查评分区分度、联合 logprob、mask、更新、恢复、显存与耗时 |
| 5 | 锁定 G6 正式配方 | 确定共同 SFT、ASR、CER 规范、Completion、NLL 定义及三组一致的正式训练预算 |
| 6 | 三组独立 RL | R1=GRPO+CER；R2=GRPO+CER+Completion；R3=GRPO+CER+NLL；各从同一 SFT 权重启动 |
| 7 | G7 统一评测 | SFT baseline 与 R1/R2/R3；独立 ASR、人工盲听、能力保留与资源开销，形成完整四组对照报告 |

ASR 校准与 G5 的具体先后可按现有可用 checkpoint 和算力安排；**在正式 G6 之前必须完成可靠性检查**，不为评分器选型阻塞无关的 G4-C/G5 工作。

- 主报告：同一留出集的 CER、WER、删除/插入/重复、截断率、空音频率、有效帧数/长度分层与盲听；如引入自然度模型，单列其指标。
- 训练报告：分项奖励、组内奖励差、同分/零优势比例、KL、有效更新数、生成长度、每组耗时、峰值显存和总训练成本。
- 锁定同起点、数据划分、采样与生成预算、评分器版本。不同 Reward 的实验优先一次改变一个因素；固定训练预算并披露实际有效动作数。
- **正式目标保留 SFT baseline + R1/R2/R3 全部四组**，不再扩展更多 RL 分支。资源不足时先降低三组共同预算或如实标记未完成的实验，不自行取消 R3 或用串联训练冒充消融。continued SFT 仅在未来明确增加预算时作为额外控制（用于区分 RL 与继续训练的收益），不列为本轮必做。结果无提升也保留证据，不编造量化收益。

## 10. 研究参考：补充设计依据，不扩大项目范围

以下来源来自此前讨论与 Q&A。更新文档前核对论文原文、仓库版本、具体章节和方法，不把引用工作的方法/结果当成本项目已实现内容。

| 工作 | 值得借鉴的内容 | 本项目如何使用 |
|---|---|---|
| [MiniMind-O](https://github.com/jingyaogong/minimind-o) | 官方分阶段 T2A/A2A/I2T、Projector-only 与更广泛训练；支持多 Parquet 样本合并 | SFT 分阶段依据；核对 trainer 中是否确有官方 RL，不把自研 GRPO 归于原版 |
| [LLaVA](https://github.com/haotian-liu/LLaVA) | 冻结主干/编码器的连接层对齐与后续指令微调 | G4-C 与后续按需 SFT 的方法参考 |
| [LoRA 原论文](https://arxiv.org/abs/2106.09685)，§7.1 Table 5；[PEFT](https://huggingface.co/docs/peft/package_reference/lora) | 比较 Q/V 与其他投影；低秩适配 | 支持 Q/V 轻量起点，不证明它适合所有模型 |
| [Qwen2.5-Omni](https://arxiv.org/html/2503.20215v1)，§3、§4.3 | 多模态分阶段对齐、混合训练；Talker 用 WER/标点停顿错误率构造 DPO 偏好 | Bridge/Talker 的训练与语音后训练参考；明确 DPO 不等于 GRPO |
| [LLM-TTS-GRPO](https://arxiv.org/html/2509.18798v1) | 现成 ASR 的 CER 和参考文本 NLL，组合奖励 | 最值得优先阅读的 Audio GRPO 奖励研究 |
| [NVIDIA CosyVoice2 GRPO 教程](https://github.com/nvidia-china-sae/mair-hub/tree/main/rl-tutorial/cosyvoice_llm) | SenseVoice 和中文拼音错误率的评分实践 | SenseVoice 作为语音 RL 评分器的工程参考，英语不照搬拼音评分 |
| [F5R-TTS](https://arxiv.org/abs/2504.02407) | WER、说话人相似度等语音 RL 奖励 | 后续多目标奖励参考，注意生成架构差异 |
| [GLM-TTS](https://arxiv.org/html/2512.14291v1) | 多奖励 GRPO | 自然度/表达力等远期研究，不纳入首轮必要条件 |

ASR 候选权重链接：[SenseVoiceSmall](https://huggingface.co/FunAudioLLM/SenseVoiceSmall) · [Qwen3-ASR-0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) · [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) · [Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo)。

## 11. Codex 本次交付要求

- 输出更新后的《Omni++ 项目方案》，将上述内容并入相应章节，避免将学习 Q&A 原封不动堆进项目文档。
- 附一份简洁的变更摘要：新增内容、修正表述、保留的原决定、需源码核对或用户决定的候选项。
- 明确哪些具体实现已经从代码核验，哪些只是设计/实验要求。核验不通过的细节标为待验证，不写成事实。
- 不修改源码、默认训练配置、模型权重、数据划分和历史实验结果，不启动训练。本次文档更新结束后，等待用户选择实际执行的实验。
