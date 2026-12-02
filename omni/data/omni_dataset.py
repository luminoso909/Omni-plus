"""将已编码的多模态样本整理成一个 batch。"""

from typing import Any

import torch
from torch.nn.utils.rnn import pad_sequence

from omni.models.config import OmniPlusConfig


class OmniCollator:
    def __init__(self, config: OmniPlusConfig) -> None:
        self.config = config

    def __call__(self, samples: list[dict[str, Any]]) -> dict[str, Any]:
        """文本整理为 [B,T]、码本为 [B,C,T]，模态特征保留逐样本列表。"""
        # 只对 token 时间轴右 padding；特征保留 list 和 None，避免打乱混合 batch
        config = self.config
        batch = {}
        pads = {
            "input_ids": config.pad_token_id if config.pad_token_id is not None else 0,
            "labels": -100,
            "attention_mask": 0,
            "audio_ids": config.audio_pad_token,
            "audio_labels": -100,
        }
        for key, padding in pads.items():
            values = [
                sample[key].T if key.startswith("audio_") else sample[key] for sample in samples
            ]
            batch[key] = pad_sequence(values, batch_first=True, padding_value=padding)
            if key.startswith("audio_"):
                batch[key] = batch[key].transpose(1, 2)
        for kind in ("audio", "image"):
            batch[f"{kind}_features"] = [sample[f"{kind}_features"] for sample in samples]
        batch["spk_emb"] = torch.stack(
            [
                sample["spk_emb"]
                if sample["spk_emb"] is not None
                else torch.zeros(config.spk_emb_size)
                for sample in samples
            ]
        )
        return batch
