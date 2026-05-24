#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AI 内容缓存 (AI Content Cache)
基于 FinSight-AI 的 contextHash + dataSnapshotHash 策略

核心理念:
    cache_key = hash(context) + hash(data_snapshot)
    - context 不变 + data 不变 → 命中缓存
    - context 改变(新 prompt) → miss（正确行为）
    - data 改变(新市场数据) → miss（正确行为）

适用场景: cron job 生成的重复性 AI 内容
    - 市场数据没变 → 不需要重新调用 LLM
    - 市场数据变了 → 自动失效，重新生成

灵感来源: FinSight-AI RedisStockAnalysisCache / InMemoryStockAnalysisCache (MIT License)
"""

import os
import json
import time
import hashlib
from pathlib import Path
from datetime import datetime, timedelta, timezone
from typing import Optional, Any, Dict
from threading import Lock


# ============================================================
# 哈希工具
# ============================================================

def _hash_str(text: str) -> str:
    """SHA256 取前 16 位 hex"""
    if not text:
        return hashlib.sha256(b"").hexdigest()[:16]
    return hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]


def _hash_obj(obj: Any) -> str:
    """对任意可序列化对象的 SHA256"""
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return _hash_str(raw)


def _merge_hashes(*hashes: str) -> str:
    """多个 hash 合并为一个"""
    return _hash_str("|".join(hashes))


# ============================================================
# 缓存条目
# ============================================================

class CacheEntry:
    """单条缓存"""
    __slots__ = (
        'cache_key', 'context_hash', 'data_hash', 'composite_hash',
        'result', 'created_at', 'expires_at', 'metadata',
    )

    def __init__(
        self,
        cache_key: str,
        context_hash: str,
        data_hash: str,
        result: Any,
        ttl_seconds: Optional[int] = None,
        metadata: Optional[Dict] = None,
    ):
        self.cache_key = cache_key
        self.context_hash = context_hash
        self.data_hash = data_hash
        self.composite_hash = _merge_hashes(context_hash, data_hash)
        self.result = result
        self.created_at = time.time()
        self.expires_at = (
            self.created_at + ttl_seconds if ttl_seconds else None
        )
        self.metadata = metadata or {}

    def is_expired(self) -> bool:
        if self.expires_at is None:
            return False
        return time.time() > self.expires_at

    def to_dict(self) -> dict:
        return {
            "cache_key": self.cache_key,
            "context_hash": self.context_hash,
            "data_hash": self.data_hash,
            "composite_hash": self.composite_hash,
            "result": self.result,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CacheEntry":
        entry = cls.__new__(cls)
        entry.cache_key = data["cache_key"]
        entry.context_hash = data["context_hash"]
        entry.data_hash = data["data_hash"]
        entry.composite_hash = data["composite_hash"]
        entry.result = data["result"]
        entry.created_at = data["created_at"]
        entry.expires_at = data.get("expires_at")
        entry.metadata = data.get("metadata", {})
        return entry


# ============================================================
# 文件系统缓存存储
# ============================================================

class FileCacheStore:
    """基于文件系统的缓存存储 (JSON)"""

    def __init__(self, cache_dir: Optional[str] = None):
        self.cache_dir = Path(cache_dir or os.path.expanduser("~/.hermes/cache/ai-cache"))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self.cache_dir / "_index.json"
        self._lock = Lock()
        self._index: Dict[str, dict] = self._load_index()

    def _load_index(self) -> dict:
        if self._index_path.exists():
            try:
                with open(self._index_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError):
                pass
        return {}

    def _save_index(self):
        with open(self._index_path, 'w', encoding='utf-8') as f:
            json.dump(self._index, f, ensure_ascii=False, indent=2)

    def _entry_path(self, cache_key: str) -> Path:
        safe_key = hashlib.sha256(cache_key.encode()).hexdigest()[:24]
        return self.cache_dir / f"{safe_key}.json"

    def get(self, cache_key: str) -> Optional[CacheEntry]:
        with self._lock:
            # 先查索引
            idx_entry = self._index.get(cache_key)
            if not idx_entry:
                return None

            # 检查过期
            expires_at = idx_entry.get("expires_at")
            if expires_at and time.time() > expires_at:
                self._remove_locked(cache_key)
                return None

            # 读文件
            entry_path = self._entry_path(cache_key)
            if not entry_path.exists():
                self._index.pop(cache_key, None)
                self._save_index()
                return None

            try:
                with open(entry_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                entry = CacheEntry.from_dict(data)
                if entry.is_expired():
                    self._remove_locked(cache_key)
                    return None
                return entry
            except (json.JSONDecodeError, IOError):
                self._remove_locked(cache_key)
                return None

    def put(self, entry: CacheEntry):
        with self._lock:
            entry_path = self._entry_path(entry.cache_key)
            with open(entry_path, 'w', encoding='utf-8') as f:
                json.dump(entry.to_dict(), f, ensure_ascii=False, indent=2)
            self._index[entry.cache_key] = {
                "context_hash": entry.context_hash,
                "data_hash": entry.data_hash,
                "composite_hash": entry.composite_hash,
                "created_at": entry.created_at,
                "expires_at": entry.expires_at,
            }
            self._save_index()

    def _remove_locked(self, cache_key: str):
        """内部使用，调用前需持有锁"""
        self._index.pop(cache_key, None)
        entry_path = self._entry_path(cache_key)
        try:
            entry_path.unlink(missing_ok=True)
        except OSError:
            pass
        self._save_index()

    def remove(self, cache_key: str):
        with self._lock:
            self._remove_locked(cache_key)

    def stats(self) -> dict:
        with self._lock:
            entries = list(self._index.values())
            total = len(entries)
            active = sum(
                1 for e in entries
                if not e.get("expires_at") or time.time() <= e["expires_at"]
            )
            total_size = sum(
                self._entry_path(k).stat().st_size
                for k in self._index
                if self._entry_path(k).exists()
            )
            return {
                "total_entries": total,
                "active_entries": active,
                "expired_entries": total - active,
                "total_size_bytes": total_size,
                "cache_dir": str(self.cache_dir),
            }


# ============================================================
# AI 缓存主类
# ============================================================

class AICache:
    """AI 内容缓存 - 基于 contextHash + dataSnapshotHash

    使用方式:
        cache = AICache()

        # 尝试获取缓存
        cached = cache.get(
            namespace="pulse-daily-brief",
            context={"prompt_template": "v4.3", "model": "deepseek-v4-pro"},
            data_snapshot={"sp500": 5320.5, "vix": 18.2, "timestamp": "2026-05-24T06:30"},
        )

        if cached:
            print("命中缓存，无需调用 LLM")
            return cached

        # 生成内容...
        result = generate_with_llm(...)

        # 存入缓存（TTL 6小时）
        cache.put(
            namespace="pulse-daily-brief",
            context={"prompt_template": "v4.3", "model": "deepseek-v4-pro"},
            data_snapshot={"sp500": 5320.5, "vix": 18.2, "timestamp": "2026-05-24T06:30"},
            result=result,
            ttl_hours=6,
        )
    """

    def __init__(
        self,
        cache_dir: Optional[str] = None,
        default_ttl_hours: float = 6.0,
    ):
        self.store = FileCacheStore(cache_dir)
        self.default_ttl_hours = default_ttl_hours

    def get(
        self,
        namespace: str,
        context: Any,
        data_snapshot: Any,
        metadata: Optional[Dict] = None,
    ) -> Optional[Any]:
        """获取缓存

        Args:
            namespace: 缓存命名空间（如 "pulse-daily-brief", "macro-charts"）
            context: 上下文（prompt 模板版本、模型名等）
            data_snapshot: 数据快照（市场数据、新闻数量等）
            metadata: 额外的元数据过滤

        Returns:
            缓存的内容，如果 miss 返回 None
        """
        context_hash = _hash_obj(context)
        data_hash = _hash_obj(data_snapshot)
        cache_key = f"{namespace}:{context_hash}:{data_hash}"

        entry = self.store.get(cache_key)
        if entry is None:
            return None

        # 额外元数据过滤
        if metadata:
            for k, v in metadata.items():
                if entry.metadata.get(k) != v:
                    return None

        return entry.result

    def put(
        self,
        namespace: str,
        context: Any,
        data_snapshot: Any,
        result: Any,
        ttl_hours: Optional[float] = None,
        metadata: Optional[Dict] = None,
    ):
        """存入缓存

        Args:
            namespace: 缓存命名空间
            context: 上下文
            data_snapshot: 数据快照
            result: 要缓存的内容
            ttl_hours: TTL（小时），None = 使用默认值
            metadata: 额外元数据
        """
        context_hash = _hash_obj(context)
        data_hash = _hash_obj(data_snapshot)
        cache_key = f"{namespace}:{context_hash}:{data_hash}"

        ttl = (ttl_hours or self.default_ttl_hours) * 3600
        entry = CacheEntry(
            cache_key=cache_key,
            context_hash=context_hash,
            data_hash=data_hash,
            result=result,
            ttl_seconds=int(ttl),
            metadata=metadata,
        )
        self.store.put(entry)

    def invalidate(self, namespace: str):
        """使整个命名空间的缓存失效"""
        with self.store._lock:  # noqa — 内部锁，已知安全
            to_remove = [
                k for k in self.store._index
                if k.startswith(f"{namespace}:")
            ]
            for k in to_remove:
                self.store._remove_locked(k)

    def stats(self) -> dict:
        return self.store.stats()

    def prune_expired(self) -> int:
        """清理过期条目，返回清理数量"""
        with self.store._lock:
            to_remove = [
                k for k, v in self.store._index.items()
                if v.get("expires_at") and time.time() > v["expires_at"]
            ]
            for k in to_remove:
                self.store._remove_locked(k)
        return len(to_remove)


# ============================================================
# 带评估的缓存工厂
# ============================================================

class QualityCachedGenerator:
    """质量把关 + 缓存 组合封装

    流程:
        1. 尝试从缓存获取
        2. 缓存 miss → 生成内容
        3. 评估内容质量
        4. 通过 → 存入缓存并返回
        5. 未通过 → 返回 None（让调用方决定重试或降级）
    """

    def __init__(
        self,
        cache: AICache,
        evaluator=None,  # Optional importing here to allow lazy init
        max_retries: int = 2,
    ):
        self.cache = cache
        self._evaluator = evaluator
        self.max_retries = max_retries

    @property
    def evaluator(self):
        if self._evaluator is None:
            from .evaluator import ContentEvaluator
            self._evaluator = ContentEvaluator()
        return self._evaluator

    def generate(
        self,
        namespace: str,
        context: Any,
        data_snapshot: Any,
        generate_fn,
        required_keywords: Optional[list] = None,
        evidence_chunks: Optional[list] = None,
        ttl_hours: Optional[float] = None,
    ) -> Optional[dict]:
        """
        Args:
            namespace: 缓存命名空间
            context: 上下文
            data_snapshot: 数据快照
            generate_fn: callable() -> str, 生成函数
            required_keywords: 必须覆盖的关键词
            evidence_chunks: 证据片段

        Returns:
            {"content": str, "quality": EvaluationResult, "from_cache": bool}
            或 None（质量不达标）
        """
        # 1. 尝试缓存
        cached = self.cache.get(namespace, context, data_snapshot)
        if cached is not None:
            result = self.evaluator.evaluate(
                cached, evidence_chunks, required_keywords
            )
            return {"content": cached, "quality": result, "from_cache": True}

        # 2. 生成 + 重试
        for attempt in range(self.max_retries + 1):
            content = generate_fn()
            if not content:
                continue

            result = self.evaluator.evaluate(
                content, evidence_chunks, required_keywords
            )

            if result.passed:
                # 存入缓存
                self.cache.put(
                    namespace, context, data_snapshot,
                    content, ttl_hours,
                )
                return {"content": content, "quality": result, "from_cache": False}

            # 重试
            if attempt < self.max_retries:
                continue

        return None


# ============================================================
# 自测
# ============================================================

if __name__ == "__main__":
    import tempfile

    # 临时目录测试
    with tempfile.TemporaryDirectory() as tmpdir:
        cache = AICache(cache_dir=tmpdir, default_ttl_hours=1)

        # 第一次 miss
        result = cache.get(
            namespace="test-brief",
            context={"template": "v4.3", "model": "deepseek"},
            data_snapshot={"sp500": 5320.5, "vix": 18.2},
        )
        print(f"第一次查询: {'命中' if result else 'miss'}")

        # 存入
        cache.put(
            namespace="test-brief",
            context={"template": "v4.3", "model": "deepseek"},
            data_snapshot={"sp500": 5320.5, "vix": 18.2},
            result="这是缓存的市场分析...",
            ttl_hours=1,
        )

        # 第二次 hit（同样数据）
        result2 = cache.get(
            namespace="test-brief",
            context={"template": "v4.3", "model": "deepseek"},
            data_snapshot={"sp500": 5320.5, "vix": 18.2},
        )
        print(f"相同数据查询: {'命中' if result2 else 'miss'}")
        if result2:
            print(f"  内容: {result2}")

        # 数据变化 → miss
        result3 = cache.get(
            namespace="test-brief",
            context={"template": "v4.3", "model": "deepseek"},
            data_snapshot={"sp500": 5350.1, "vix": 20.1},  # 不同
        )
        print(f"数据变化查询: {'命中' if result3 else 'miss'} (应该 miss)")

        # 统计
        print(f"\n缓存统计: {cache.stats()}")
