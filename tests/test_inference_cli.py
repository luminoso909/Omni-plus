"""真实 Qwen/Talker/Mimi 小模型通过推理入口生成文本和 WAV。"""

import hashlib
from pathlib import Path

import pytest
import soundfile
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import (
    MimiConfig,
    MimiModel,
    PreTrainedTokenizerFast,
    Qwen3Config,
    Qwen3ForCausalLM,
)

from omni.inference import cli
from omni.models.config import OmniPlusConfig
from omni.models.model_omni_v2 import OmniPlusOmni
from omni.models.thinker.qwen_backend import QwenBackend
from omni.training.adapters import export_adapter


def save_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    qwen_path = tmp_path / "qwen"
    special = ["<pad>", "<eos>", "<image-slot>", "<audio-slot>"]
    words = special + ["?", "answer", "assistant", "hello"]
    vocabulary = {word: index for index, word in enumerate(words)}
    base = Tokenizer(WordLevel(vocabulary, unk_token="?"))
    base.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=base,
        pad_token=special[0],
        eos_token=special[1],
        additional_special_tokens=special[2:],
        chat_template="{{ messages[0].content }} assistant",
    )
    tokenizer.save_pretrained(qwen_path)
    native = Qwen3Config(
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        intermediate_size=32,
        vocab_size=len(words),
        pad_token_id=0,
        eos_token_id=1,
    )
    thinker = Qwen3ForCausalLM(native)
    with torch.no_grad():
        # 固定回答，确保回归覆盖文本写盘和完整的音频码本帧。
        for parameter in thinker.model.layers.parameters():
            parameter.zero_()
        thinker.model.embed_tokens.weight.fill_(1)
        thinker.lm_head.weight.zero_()
        thinker.lm_head.weight[vocabulary["answer"]].fill_(1)
    thinker.save_pretrained(qwen_path)
    config = OmniPlusConfig(
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=32,
        vocab_size=len(words),
        pad_token_id=0,
        eos_token_id=[1],
        image_ids=[2],
        image_special_token=special[2],
        image_hidden_size=3,
        audio_ids=[3],
        audio_special_token=special[3],
        audio_hidden_size=4,
        talker_hidden_size=16,
        talker_num_attention_heads=2,
        talker_num_key_value_heads=1,
        talker_intermediate_size=32,
        talker_adapter_rank=4,
        num_talker_hidden_layers=2,
        num_audio_codebooks=2,
        audio_codebook_size=16,
        audio_vocab_size=20,
        audio_pad_token=17,
        audio_stop_token=18,
        audio_spk_token=19,
    )
    model = OmniPlusOmni(QwenBackend(thinker), config)
    with torch.no_grad():
        for parameter in model.talker.lm_head.parameters():
            parameter.zero_()
    artifacts = tmp_path / "checkpoint.pt", tmp_path / "adapter.pt"
    settings = {"model": {"kind": "qwen3"}, "lora": {"enabled": False}}
    torch.save(
        {
            "config": config.to_dict(),
            "model": model.state_dict(),
            "progress": {"identity": {"settings": settings}},
        },
        artifacts[0],
    )
    base_files = {
        f"qwen/{name}": hashlib.sha256((qwen_path / name).read_bytes()).hexdigest()
        for name in ("model.safetensors", "tokenizer.json")
    }
    export_adapter(artifacts[1], model, {"model_kind": "qwen3", "qwen_assets": base_files})
    mimi = MimiModel(
        MimiConfig(
            sampling_rate=800,
            frame_rate=50,
            hidden_size=16,
            num_filters=4,
            upsampling_ratios=[4, 2],
            codebook_size=16,
            codebook_dim=8,
            vector_quantization_hidden_dimension=8,
            num_quantizers=2,
            upsample_groups=16,
            num_hidden_layers=1,
            intermediate_size=32,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
    )
    mimi.save_pretrained(tmp_path / "model" / "mimi")
    return qwen_path, *artifacts


def test_inference_cli_writes_text_and_speech_from_both_artifacts(tmp_path, monkeypatch):
    torch.manual_seed(42)
    qwen_path, checkpoint, adapter = save_fixture(tmp_path)
    # 固定编码器接口测试输入媒体的路径和特征注入。其余推理使用真实的小模型。
    media_paths = []

    def encoder(width):
        def load(path):
            def encode(media):
                media_paths.append((path.name, media.name))
                return torch.ones(2, width)

            return encode

        return load

    monkeypatch.setattr(cli, "SiglipEncoder", encoder(3))
    monkeypatch.setattr(cli, "SenseVoiceEncoder", encoder(4))
    monkeypatch.setenv("OMNIPLUS_QWEN_DIR", str(qwen_path))
    monkeypatch.setenv("OMNIPLUS_MEDIA_ROOT", str(tmp_path))
    monkeypatch.setenv("OMNIPLUS_WORKSPACE", str(tmp_path / "work"))
    for artifact in (checkpoint, adapter):
        cli.main(
            [
                "--checkpoint",
                str(artifact),
                "--prompt",
                "hello <image> <audio>",
                "--image",
                "picture.png",
                "--audio",
                "question.wav",
                "--speak",
                "--max-new-tokens",
                "4",
            ]
        )

    assert (
        media_paths
        == [
            ("SenseVoiceSmall", "question.wav"),
            ("siglip2-base-p32-256-ve", "picture.png"),
        ]
        * 2
    )
    runs = list((tmp_path / "work" / "inference").glob("run-*"))
    assert len(runs) == 2
    for run in runs:
        assert (run / "response.txt").read_text().split() == ["answer"] * 4
        result = soundfile.info(run / "response.wav")
        assert result.samplerate == 800 and result.channels == 1 and result.frames > 0


def test_cli_requires_checkpoint_for_media():
    with pytest.raises(SystemExit, match="2"):
        cli.parse_args(["--qwen-only", "--prompt", "hello", "--speak"])
