"""准备数据、训练 OmniPlus、恢复训练与评测。"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from omni.assets import workspace_dir
from omni.training.r3_local import (
    build_model,
    configure_parameters,
    data_contract,
    evaluate_run,
    inspect_sft_run,
    prepare,
    read_settings,
    smoke,
)
from omni.training.run_source import check_source_root

ROOT = Path(__file__).resolve().parents[1]
SFT_COMMANDS = ("inspect", "prepare", "smoke", "train", "resume", "evaluate", "demo", "profile")
GRPO_COMMANDS = ("grpo-smoke", "grpo-train", "grpo-resume", "grpo-evaluate", "grpo-profile")
METADATA_COMMANDS = {"inspect", "prepare"}
EVALUATION_COMMANDS = {"evaluate", "demo"}


def argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=SFT_COMMANDS + GRPO_COMMANDS)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, help="审计 JSONL 路径，同时固定其 SHA-256")
    parser.add_argument("--dry-run", action="store_true", help="核对配置、资产、缓存和预算")
    parser.add_argument("--run-dir", type=Path, help="默认在临时工作区创建运行目录")
    parser.add_argument("--resume", type=Path, help="恢复或评估使用的完整 Checkpoint")
    parser.add_argument("--baseline", action="store_true", help="GRPO 评测配置指定的初始策略")
    parser.add_argument("--steps", type=int, help="目标总 optimizer steps，含已恢复步数")
    return parser


def resolve_paths(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> tuple[Path | None, Path | None]:
    if args.baseline and args.command != "grpo-evaluate":
        parser.error("--baseline 仅用于 grpo-evaluate")
    if args.command in METADATA_COMMANDS and any(
        value is not None for value in (args.resume, args.steps, args.run_dir)
    ):
        parser.error("inspect / prepare 不使用 --resume / --steps / --run-dir")
    if args.command in EVALUATION_COMMANDS and args.steps is not None:
        parser.error("--steps 仅用于训练或资源 Profile")
    if args.command in EVALUATION_COMMANDS | {"resume"} and args.resume is None:
        parser.error("resume / evaluate / demo 需要 --resume CHECKPOINT")

    checkpoint = ROOT / args.resume if args.resume else None
    run_dir = ROOT / args.run_dir if args.run_dir else None
    if run_dir is None and not args.dry_run and args.command not in METADATA_COMMANDS:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        run_dir = workspace_dir() / "runs" / f"{args.command}-{stamp}-{uuid4().hex[:8]}"
    if checkpoint is not None and not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if run_dir is not None and run_dir.exists():
        raise FileExistsError(run_dir)
    return checkpoint, run_dir


def run_sft(
    args: argparse.Namespace,
    checkpoint: Path | None,
    run_dir: Path | None,
) -> dict:
    config = ROOT / args.config
    if args.manifest is None:
        settings = read_settings(config, ROOT)
    else:
        settings = read_settings(config, ROOT, manifest=args.manifest)

    if args.dry_run or args.command == "inspect":
        return inspect(args, settings, checkpoint)
    if args.command == "prepare":
        return prepare(settings, ROOT)
    if args.command in EVALUATION_COMMANDS:
        return evaluate_run(settings, ROOT, run_dir, checkpoint, demo=args.command == "demo")
    return smoke(
        settings,
        ROOT,
        run_dir,
        resume=checkpoint,
        steps=args.steps,
        command=args.command,
    )


def inspect(args: argparse.Namespace, settings: dict, checkpoint: Path | None) -> dict:
    contract = data_contract(settings, ROOT)
    model = build_model(settings, ROOT, meta=True)
    preflight = None
    if args.command not in METADATA_COMMANDS:
        limit = settings["training"]["steps"]
        target = args.steps if args.steps is not None else limit
        if not 0 < target <= limit:
            raise ValueError("--steps 超出配置中的预算")
        if (args.command == "smoke" and target > 10) or (
            args.command == "profile" and target > 100
        ):
            raise ValueError("smoke 最多 10 步；profile 最多 100 步")
        preflight = inspect_sft_run(
            model, settings, ROOT, contract, command=args.command, resume=checkpoint, target=target
        )
    execution = "metadata_only_no_forward"
    if preflight is not None:
        execution = "preflight_no_forward"
    return dict(
        status="validated",
        dry_run=args.dry_run,
        execution=execution,
        model_kind=settings["model"]["kind"],
        parameter_groups=configure_parameters(model, settings["training"]["recipe"]),
        model_config=model.config.to_dict(),
        assets=contract,
        training=settings["training"],
        preflight=preflight,
        commands=list(SFT_COMMANDS),
    )


def main() -> None:
    parser = argument_parser()
    args = parser.parse_args()
    check_source_root(ROOT)
    checkpoint, run_dir = resolve_paths(parser, args)
    if args.command in GRPO_COMMANDS:
        from omni.training.r6_local import inspect_run, read_grpo_settings, run_grpo

        settings = read_grpo_settings(ROOT / args.config, ROOT, manifest=args.manifest)
        options = dict(
            resume=checkpoint,
            steps=args.steps,
            command=args.command,
            baseline=args.baseline,
        )
        if args.dry_run:
            result = inspect_run(settings, ROOT, run_dir=run_dir, **options)
        else:
            result = run_grpo(settings, ROOT, run_dir, **options)
    else:
        result = run_sft(args, checkpoint, run_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
