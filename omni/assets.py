"""模型资产与临时工作区的默认位置。"""

import os
import tempfile
from pathlib import Path

DATA_DIR = Path.home() / "projects" / "data"


def qwen_dir() -> Path:
    return Path(os.environ.get("OMNIPLUS_QWEN_DIR", DATA_DIR / "Qwen3-1.7B")).expanduser()


def media_root() -> Path:
    return Path(os.environ.get("OMNIPLUS_MEDIA_ROOT", DATA_DIR / "Omni++")).expanduser()


def workspace_dir() -> Path:
    default = Path(tempfile.gettempdir()) / "omniplus"
    return Path(os.environ.get("OMNIPLUS_WORKSPACE", default)).expanduser()
