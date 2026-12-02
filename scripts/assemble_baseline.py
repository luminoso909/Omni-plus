"""组合已训练的语音组件和两路 Projector，导出 B0 权重及来源。"""

import argparse
import json
from pathlib import Path

import torch

from omni.training.r3_local import (
    adapter_identity,
    build_model,
    data_contract,
    read_settings,
    run_identity,
    runtime_asset_hashes,
)
from omni.training.run_source import digest

ROOT = Path(__file__).resolve().parents[1]
B0_COMPONENTS = ("components_checkpoint", "audio_checkpoint", "vision_checkpoint")


def parents(identity: dict, root: Path) -> list[tuple[str, Path]]:
    initialization = identity["settings"]["model"].get("initialization", {})
    return [
        (identity["initialization_sha256"][name], root / value)
        for name, value in initialization.items()
        if value and name.endswith("_checkpoint")
    ]


def collect_sources(
    identity: dict,
    contract: dict,
    overrides: dict[str, tuple[Path, Path]],
    root: Path,
) -> dict:
    """整理 Checkpoint 及其祖先的可读路径，核对绑定的缓存清单。"""
    entries = {}
    pending = parents(identity, root)
    expected_assets = runtime_asset_hashes(contract["assets"])
    while pending:
        expected_sha, checkpoint = pending.pop()
        if expected_sha in entries:
            continue
        explicit = overrides.get(expected_sha)
        if explicit:
            checkpoint = explicit[0]
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"找不到来源权重 {checkpoint}，可用 --source 指定搬迁后的文件。"
            )
        if digest(checkpoint) != expected_sha:
            raise ValueError(f"来源权重摘要不匹配：{checkpoint}")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        source_identity = payload.get("progress", {}).get("identity")
        del payload
        if not source_identity:
            raise ValueError(f"B0 需要包含数据来源的完整训练 Checkpoint：{checkpoint}")
        cache = (
            explicit[1]
            if explicit
            else root / source_identity["settings"]["data"]["cache_dir"] / "manifest.json"
        )
        if not cache.is_file():
            raise FileNotFoundError(f"找不到来源缓存 {cache}，可用 --source 指定其原始清单。")
        if digest(cache) != source_identity["data_manifest_sha256"]:
            raise ValueError(f"来源缓存摘要不匹配：{cache}")
        source_contract = json.loads(cache.read_text())["contract"]
        if runtime_asset_hashes(source_contract["assets"]) != expected_assets:
            raise ValueError(f"组件训练使用了不同的基础模型、Tokenizer 或媒体资产：{checkpoint}")
        entries[expected_sha] = {
            "checkpoint": str(checkpoint.resolve()),
            "cache_manifest": str(cache.resolve()),
        }
        pending.extend(parents(source_identity, root))
    return entries


def assemble(
    config: Path,
    manifest: Path,
    output: Path,
    sources: list[tuple[Path, Path]],
    root: Path = ROOT,
) -> dict:
    """复用 SFT 初始化装配 B0，记录零次参数更新。"""
    settings = read_settings(root / config, root, manifest=manifest)
    initialization = settings["model"].get("initialization", {})
    if not all(initialization.get(key) for key in B0_COMPONENTS):
        raise ValueError("请提供已训练的 T2A 权重、Audio Projector 和 Vision Projector。")
    if settings["lora"].get("enabled"):
        raise ValueError("B0 组装方案使用同一份冻结 Qwen；请在后续训练配置中开启 LoRA。")
    contract = data_contract(settings, root)
    cache = root / settings["data"]["cache_dir"] / "manifest.json"
    if not cache.is_file():
        raise FileNotFoundError(f"找不到 B0 缓存 {cache}，请先用同一配置和清单执行 prepare。")
    if json.loads(cache.read_text())["contract"] != contract:
        raise ValueError(f"B0 缓存与当前配置或数据不一致：{cache}")
    identity = run_identity(settings, root)
    overrides = {
        digest(checkpoint): (checkpoint, source_cache) for checkpoint, source_cache in sources
    }
    entries = collect_sources(identity, contract, overrides, root)

    model = build_model(settings, root).eval()
    if model.bridge_spec["kind"] != "fixed":
        raise ValueError("共同起点 B0 使用 Fixed Bridge。")

    output = output.resolve()
    output.mkdir(parents=True)
    checkpoint = output / "b0.pt"
    torch.save(
        {
            "artifact": "baseline_assembly",
            "model": model.state_dict(),
            "config": model.config.to_dict(),
            "progress": {"step": 0, "identity": identity},
        },
        checkpoint,
    )
    checkpoint_sha = digest(checkpoint)
    entries[checkpoint_sha] = {
        "checkpoint": str(checkpoint),
        "cache_manifest": str(cache.resolve()),
    }
    lineage = output / "lineage.json"
    lineage.write_text(json.dumps(entries, ensure_ascii=False, indent=2) + "\n")
    result = {
        "status": "assembled",
        "step": 0,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_sha,
        "lineage": str(lineage),
        "config": settings,
        "asset_identity": adapter_identity(settings, contract),
        "data_manifest_sha256": identity["data_manifest_sha256"],
        "data_contract": contract,
    }
    (output / "manifest.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="填写三份组件来源的配置")
    parser.add_argument("--manifest", type=Path, required=True, help="B0 的审计 JSONL")
    parser.add_argument("--output-dir", type=Path, required=True, help="外部工作区中的新目录")
    parser.add_argument(
        "--source",
        type=Path,
        action="append",
        nargs=2,
        default=[],
        metavar=("CHECKPOINT", "CACHE_MANIFEST"),
        help="来源权重及其原始缓存清单。来源路径变更时重复传入此选项。",
    )
    args = parser.parse_args()
    result = assemble(args.config, args.manifest, args.output_dir, args.source)
    print(result["checkpoint"])
    print(result["lineage"])


if __name__ == "__main__":
    main()
