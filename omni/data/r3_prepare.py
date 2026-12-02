"""按媒体身份划分数据，读取与资产版本绑定的 Tensor 缓存。"""

import hashlib
import json
import random
from pathlib import Path

import torch

from omni.data.prepare import content_hash

SPLITS = ("train", "validation", "test")


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def group_records(records: list[dict], history: dict[str, str]) -> list[dict]:
    """同媒体跨字段/来源去重；连接多个媒体的记录属于同一个传递闭包。"""
    parents = list(range(len(records)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    owners = {}
    for index, item in enumerate(records):
        for identity in item["media_ids"]:
            if identity in owners:
                parents[find(index)] = find(owners[identity])
            owners[identity] = index
    groups = {}
    for index, item in enumerate(records):
        groups.setdefault(find(index), []).append(item)
    result = []
    for items in groups.values():
        assignments = {history[item["record_id"]] for item in items if item["record_id"] in history}
        if len(assignments) > 1:
            raise ValueError("同一媒体组已出现在不同历史 split，拒绝重新分配。")
        split = next(iter(assignments), "test")
        group_id = content_hash(
            sorted({identity for item in items for identity in item["media_ids"]})
        )
        for item in items:
            result.append(dict(item, group_id=group_id, split=split))
    return result


def select_records(records: list[dict], count: int, seed: int) -> list[dict]:
    """保留历史训练/验证归属，未使用媒体才进入本地工程 Test。"""
    holdout = max(1, count // 10)
    quotas = dict(train=count - 2 * holdout, validation=holdout, test=holdout)
    chosen, seen = [], set()
    rng = random.Random(seed)
    for split, quota in quotas.items():
        pool = sorted(
            (row for row in records if row["split"] == split), key=lambda row: row["record_id"]
        )
        rng.shuffle(pool)
        accepted = []
        for row in pool:
            if row["group_id"] not in seen:
                seen.add(row["group_id"])
                accepted.append(row)
            if len(accepted) == quota:
                break
        if len(accepted) != quota:
            raise ValueError(f"{split} 独立媒体不足：需要 {quota}，得到 {len(accepted)}。")
        chosen.extend(accepted)
    return chosen


def load_prepared(cache_dir: Path, split: str, expected_contract: dict) -> list[dict]:
    """校验文件内容和完整处理契约，再读 CPU Tensor；Test 仅供显式数据审计。"""
    if split not in SPLITS:
        raise ValueError("split 必须是 train/validation/test。")
    manifest = json.loads((cache_dir / "manifest.json").read_text())
    if manifest["contract"] != expected_contract:
        raise ValueError("缓存版本不匹配，必须使用新目录重新准备。")
    path = cache_dir / f"{split}.pt"
    if file_hash(path) != manifest["files"][path.name]:
        raise ValueError(f"缓存校验失败：{path.name}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["contract_id"] != content_hash(manifest["contract"]):
        raise ValueError("缓存契约摘要不一致。")
    return payload["samples"]
