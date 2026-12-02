## 一、项目与阶段

1. 以 [Omni++ 项目方案](docs/Omni++项目方案.md) 为主线。当前目标是验收基础能力、建立共同起点 B0，再用 Fixed 和 Weighted Bridge 完成同预算对照。正式训练及云任务按用户授权推进。
2. 用户学习并实现核心算法。Codex 主要负责工程设施、测试、调试与文档。大规模改写 Thinker、Talker、Bridge、Projector、SFT、GRPO、KV Cache 或流式推理前须有明确任务范围。
3. MiniMind-O 用作学习参考。引入上游材料前核实许可证，记录归属与改动。

## 二、工程

1. 使用 Python 3.12、类型标注和直观的 PyTorch 模块。说明 Tensor 形状，以及 mask、dtype 和 device 的语义。
2. 变量与函数用 snake_case，类用 PascalCase。优先复用现有逻辑。依赖统一写入 pyproject.toml。
3. 修改后运行相关 pytest 和 Ruff。数据划分、资产身份、训练恢复和实际加载的源码必须可复核。

## 三、资产与实验

1. 模型与 Tokenizer 置于外部 `~/projects/data`。运行缓存、日志、生成结果和完整 checkpoint 放到临时工作区或用户指定的外部磁盘。
2. 大型模型或数据下载、正式训练、付费 API 与云任务需要用户授权。正式跑数前确定使用的 GPU、数据、预算和验收步骤。
3. 每次运行使用新的路径。实验摘要可提交到 experiments，记录命令、设备、数据版本、权重版本及结果。区分离线测试、小样本工程验收和正式训练。密钥、完整权重、原始媒体、虚拟环境和缓存留在 Git 外。
