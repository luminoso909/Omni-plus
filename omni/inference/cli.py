"""从本地模型资产和训练产物运行单轮推理。"""

import argparse
import hashlib
import sys
import tempfile
from pathlib import Path

import torch
from torch import Tensor
from transformers import (
    AutoTokenizer,
    GenerationConfig,
    MimiModel,
    PreTrainedTokenizerBase,
    Qwen3ForCausalLM,
)

from omni.assets import media_root, qwen_dir, workspace_dir
from omni.data.qwen_omni import QwenOmniFormatter
from omni.inference.codec import MimiCodec, save_audio
from omni.inference.streaming import stream_waveform
from omni.models.config import OmniPlusConfig
from omni.models.encoders.model_encoders import SenseVoiceEncoder, SiglipEncoder
from omni.models.model_omni_v2 import OmniPlusOmni
from omni.models.thinker.qwen_backend import QwenBackend, load_qwen
from omni.training.adapters import apply_adapter, inject_lora


def verify_qwen_assets(path: Path, assets: dict[str, str]) -> None:
    """检查 Adapter 绑定的模型与分词器文件。"""
    for name, expected in assets.items():
        filename = name.removeprefix("qwen/")
        if filename in {".gitattributes", "LICENSE", "README.md"}:
            continue
        with (path / filename).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected:
            raise ValueError(f"Adapter 所需的 Qwen 文件与本地版本不一致：{filename}")


def load_omni(path: Path, qwen_path: Path) -> OmniPlusOmni:
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    metadata = payload.get("metadata")
    if metadata is None:
        config = payload["config"]
        settings = payload["progress"]["identity"]["settings"]
        model_kind = settings["model"]["kind"]
        lora = settings["lora"]
    else:
        config = metadata["config"]
        identity = metadata["identity"]
        model_kind = identity["model_kind"]
        lora = metadata["lora"]
    if model_kind != "qwen3":
        raise ValueError("此推理入口需要基于完整 Qwen3 训练的 checkpoint 或 Adapter。")

    if metadata is not None:
        verify_qwen_assets(qwen_path, identity["qwen_assets"])
    thinker = load_qwen(qwen_path)
    model = OmniPlusOmni(QwenBackend(thinker), OmniPlusConfig(**config))
    inject_lora(thinker, lora)
    if metadata is None:
        model.load_state_dict(payload["model"], strict=True)
    else:
        apply_adapter(payload, model, identity)
    return model.eval()


def generate_text(
    model: Qwen3ForCausalLM, tokenizer: PreTrainedTokenizerBase, prompt: str, steps: int
) -> str:
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    generation = GenerationConfig(
        eos_token_id=model.generation_config.eos_token_id, pad_token_id=tokenizer.pad_token_id
    )
    output = model.generate(**inputs, max_new_tokens=steps, generation_config=generation)
    return tokenizer.decode(output[0, inputs["input_ids"].shape[-1] :], skip_special_tokens=True)


def generate_omni(
    model: OmniPlusOmni,
    tokenizer: PreTrainedTokenizerBase,
    args: argparse.Namespace,
) -> tuple[str, Tensor | None, int | None]:
    models = args.media_root / "model"
    speech = SenseVoiceEncoder(models / "SenseVoiceSmall")(args.audio) if args.audio else None
    image = SiglipEncoder(models / "siglip2-base-p32-256-ve")(args.image) if args.image else None
    formatter = QwenOmniFormatter(tokenizer, model.config, model.config.max_position_embeddings)
    prompt = formatter.prompt(
        [{"role": "user", "content": args.prompt}], audio_features=speech, image_features=image
    )
    events = model.stream_generate(
        prompt["input_ids"].unsqueeze(0).to(args.device),
        max_new_tokens=args.max_new_tokens,
        audio_features=[speech] if speech is not None else None,
        image_features=[image] if image is not None else None,
    )
    tokens, chunks = [], []
    if args.speak:
        codec = MimiCodec(
            MimiModel.from_pretrained(models / "mimi", local_files_only=True),
            num_codebooks=model.config.num_audio_codebooks,
        )
        for event in stream_waveform(events, codec):
            if event.token is not None:
                tokens.append(event.token.item())
            if event.waveform is not None:
                chunks.append(event.waveform)
    else:
        for token, _ in events:
            if token is None:
                break
            tokens.append(token.item())
        events.close()

    text = tokenizer.decode(tokens, skip_special_tokens=True)
    if chunks:
        return text, torch.cat(chunks), codec.sampling_rate
    return text, None, None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="从本地权重输出文字或语音。")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--checkpoint", type=Path, help="Omni++ 完整 Checkpoint 或 Adapter")
    mode.add_argument("--qwen-only", action="store_true", help="仅使用原始 Qwen3 生成文字")
    parser.add_argument("--prompt", required=True, help="用户提示")
    parser.add_argument("--audio", type=Path, help="输入录音")
    parser.add_argument("--image", type=Path, help="输入图片")
    parser.add_argument("--speak", action="store_true", help="同时尝试保存语音")
    parser.add_argument("--qwen-dir", type=Path, default=qwen_dir(), help="Qwen3 本地模型目录")
    parser.add_argument("--media-root", type=Path, default=media_root(), help="外部媒体资产目录")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--max-new-tokens", type=int, default=128, help="生成步数上限")
    parser.add_argument("--output-dir", type=Path, help="新建的输出目录，默认使用临时工作区")
    args = parser.parse_args(argv)
    if args.qwen_only and (args.speak or args.audio or args.image):
        parser.error("--qwen-only 仅支持文字输入和文字输出。")
    if args.max_new_tokens < 1 or not args.prompt.strip():
        parser.error("需要非空的 --prompt 和正数 --max-new-tokens。")
    return args


def output_dir(path: Path | None) -> Path:
    if path is not None:
        path = path.expanduser()
        path.mkdir(parents=True)
        return path
    root = workspace_dir() / "inference"
    root.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="run-", dir=root))


@torch.inference_mode()
def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    args.qwen_dir = args.qwen_dir.expanduser()
    args.media_root = args.media_root.expanduser()
    tokenizer = AutoTokenizer.from_pretrained(args.qwen_dir, local_files_only=True)
    if args.qwen_only:
        model = load_qwen(args.qwen_dir).to(args.device)
        text = generate_text(model, tokenizer, args.prompt, args.max_new_tokens)
        waveform, sampling_rate = None, None
    else:
        omni = load_omni(args.checkpoint.expanduser(), args.qwen_dir).to(args.device)
        text, waveform, sampling_rate = generate_omni(omni, tokenizer, args)

    destination = output_dir(args.output_dir)
    (destination / "response.txt").write_text(text + "\n", encoding="utf-8")
    if waveform is not None:
        save_audio(destination / "response.wav", waveform, sampling_rate)
    elif args.speak:
        print("本次生成没有完整语音帧，已保存文字。", file=sys.stderr)
    print(text)
    print(f"输出目录 {destination}", file=sys.stderr)
