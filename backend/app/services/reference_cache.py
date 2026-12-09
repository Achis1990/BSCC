"""按招标文件内容复用倒排索引，避免同一组招标文件在每个任务里重复建索引。

多个任务使用同一组招标文件时，matcher 的构建结果完全相同。这里以招标文件解析
内容的 SHA-256 为键做一个有界缓存：只影响构建次数，不改变 matcher 的内容，也不
参与相似度计算。

matcher 在 ``apply_reference_filter`` 中只读，可安全跨任务共享；缓存满后按最近
最少使用淘汰，避免长期占用内存。
"""
from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from typing import Any, Callable

MAX_ENTRIES = 4

_cache: "OrderedDict[str, Any]" = OrderedDict()
_lock = threading.Lock()


def bytes_digest(data: bytes) -> str:
    """计算招标文件合并内容的 SHA-256 摘要，作为缓存键。"""
    return hashlib.sha256(data).hexdigest()


def get_or_build(digest: str, builder: Callable[[], Any]) -> Any:
    """命中缓存直接返回，未命中时构建并写入有界 LRU 缓存。"""
    with _lock:
        cached = _cache.get(digest)
        if cached is not None:
            _cache.move_to_end(digest)
            return cached
    value = builder()
    with _lock:
        _cache[digest] = value
        _cache.move_to_end(digest)
        while len(_cache) > MAX_ENTRIES:
            _cache.popitem(last=False)
    return value


def clear() -> None:
    """清空缓存，供测试或运维使用。"""
    with _lock:
        _cache.clear()
