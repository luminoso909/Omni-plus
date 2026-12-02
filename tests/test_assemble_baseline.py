"""组装权重可以热启动，并保留可验证的组件与祖先路径。"""

import json
from pathlib import Path

import pytest
import torch
from test_r3_training import tiny_model

from omni.training.r3_local import initialize_components, read_bridge_base
from omni.training.run_source import digest
from scripts import assemble_baseline


def write_source(tmp_path, name, state, contract, parent=None):
    cache = tmp_path / f"{name}-cache" / "manifest.json"
    cache.parent.mkdir()
    cache.write_text(json.dumps({"contract": contract}))
    settings = {
        "model": {"initialization": {}},
        "data": {"cache_dir": str(cache.parent)},
    }
    parents = {}
    if parent is not None:
        settings["model"]["initialization"]["components_checkpoint"] = "/old-path/pretrain.pt"
        parents["components_checkpoint"] = digest(parent)
    if name == "ancestor":
        settings["data"]["cache_dir"] = "/old-path/cache"
    path = tmp_path / f"{name}.pt"
    torch.save(
        {
            "model": state,
            "progress": {
                "identity": {
                    "settings": settings,
                    "initialization_sha256": parents,
                    "data_manifest_sha256": digest(cache),
                }
            },
        },
        path,
    )
    return path, cache


def test_assemble_imports_components_and_recovers_relocated_ancestor(tmp_path, monkeypatch):
    root = Path(assemble_baseline.__file__).resolve().parents[1]
    contract = {"assets": {}, "qwen_revision": "fixture"}
    source_model = tiny_model()
    state = {name: torch.ones_like(value) for name, value in source_model.state_dict().items()}
    ancestor, ancestor_cache = write_source(tmp_path, "ancestor", state, contract)
    t2a, _ = write_source(tmp_path, "t2a", state, contract, ancestor)
    audio, _ = write_source(tmp_path, "audio", {k: v * 2 for k, v in state.items()}, contract)
    vision, _ = write_source(tmp_path, "vision", {k: v * 3 for k, v in state.items()}, contract)
    cache = tmp_path / "b0-cache"
    cache.mkdir()
    (cache / "manifest.json").write_text(json.dumps({"contract": contract}))
    settings = {
        "model": {
            "kind": "tiny",
            "initialization": {
                "components_checkpoint": str(t2a),
                "audio_checkpoint": str(audio),
                "vision_checkpoint": str(vision),
            },
        },
        "data": {"cache_dir": str(cache)},
        "training": {"seed": 42},
        "lora": {"enabled": False},
    }

    def build_model(config, source_root):
        model = tiny_model()
        initialize_components(model, config, source_root)
        return model

    monkeypatch.setattr(assemble_baseline, "read_settings", lambda *_args, **_kwargs: settings)
    monkeypatch.setattr(assemble_baseline, "data_contract", lambda *_args: contract)
    monkeypatch.setattr(assemble_baseline, "build_model", build_model)
    config = tmp_path / "b0.yaml"
    records = tmp_path / "t2a.jsonl"
    output = tmp_path / "b0"
    with pytest.raises(FileNotFoundError, match="--source"):
        assemble_baseline.assemble(config, records, output, [], root)

    result = assemble_baseline.assemble(config, records, output, [(ancestor, ancestor_cache)], root)
    assert result["step"] == 0
    lineage = json.loads((output / "lineage.json").read_text())
    assert len(lineage) == 5
    assert lineage[digest(ancestor)] == {
        "checkpoint": str(ancestor),
        "cache_manifest": str(ancestor_cache),
    }
    target = settings | {
        "model": {
            "kind": "tiny",
            "initialization": {
                "bridge_base_checkpoint": result["checkpoint"],
                "bridge_base_manifest": str(output / "manifest.json"),
                "bridge_base_lineage": result["lineage"],
            },
        }
    }
    payload = read_bridge_base(
        target, root, contract, {"bridge_base_checkpoint": result["checkpoint_sha256"]}
    )
    assert payload["progress"]["step"] == 0
    weights = payload["model"]
    assert weights["talker.audio_scale"].eq(1).all()
    assert weights["audio_proj.mlp.0.weight"].eq(2).all()
    assert weights["vision_proj.mlp.0.weight"].eq(3).all()
