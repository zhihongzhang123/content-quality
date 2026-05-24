#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
内容质量工具包 (Content Quality Toolkit)

提供:
    ContentEvaluator  — RAG 风格 6 维内容质量评估
    AICache            — contextHash + dataSnapshotHash 缓存
    QualityCachedGenerator — 评估+缓存组合封装
"""

from .evaluator import (
    ContentEvaluator,
    EvaluationResult,
    DimensionScore,
    quick_eval,
    evaluate_and_report,
)

from .cache import (
    AICache,
    QualityCachedGenerator,
    FileCacheStore,
    CacheEntry,
    _hash_str,
    _hash_obj,
)

__all__ = [
    # evaluator
    "ContentEvaluator",
    "EvaluationResult",
    "DimensionScore",
    "quick_eval",
    "evaluate_and_report",
    # cache
    "AICache",
    "QualityCachedGenerator",
    "FileCacheStore",
    "CacheEntry",
    "_hash_str",
    "_hash_obj",
]
__version__ = "0.1.0"
