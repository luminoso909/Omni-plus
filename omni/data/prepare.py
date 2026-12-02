"""数据契约使用的稳定内容摘要。"""

import hashlib
import json
from collections.abc import Mapping
from typing import Any


def content_hash(value: Any) -> str:
    # 媒体只保留内容摘要参与记录哈希，不把大段 bytes 转成 JSON 文本
    def normalize(item: Any) -> Any:
        if isinstance(item, bytes):
            return {"bytes_sha256": hashlib.sha256(item).hexdigest()}
        if isinstance(item, Mapping):
            return {key: normalize(val) for key, val in sorted(item.items())}
        if isinstance(item, (list, tuple)):
            return [normalize(val) for val in item]
        return item

    text = json.dumps(normalize(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()
