#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
内容质量评估框架 (Content Quality Evaluator)
基于 FinSight-AI 的 RAG 评估方法论改造

适用场景: AI 生成的金融分析内容（博客文章/简报/推送）
6 维评分，输出总分 + 各维度分 + pass/fail

灵感来源: FinSight-AI RagEvaluationService (MIT License)
"""

import re
import json
import hashlib
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Dict, Optional, Tuple
from collections import Counter


# ============================================================
# 中文金融内容幻觉词黑名单
# ============================================================
HALLUCINATION_RISKY_WORDS_CN = [
    # 绝对化断言
    "必然", "保证", "确定", "绝对", "百分之百", "毋庸置疑", "板上钉钉",
    # 夸大承诺
    "无风险", "稳赚", "翻倍", "暴富", "抄底必胜", "只涨不跌",
    # 单一归因
    "唯一原因", "全部因为", "完全由于",
    # 过度预测
    "必定上涨", "必然下跌", "永远不会", "铁定",
    # 无依据建议
    "赶紧买入", "马上卖出", "闭眼买", "无脑入",
]

POSITIVE_SIGNAL_WORDS = [
    "改善", "增长", "优势", "利好", "上行", "突破", "回升", "复苏",
    "创新高", "扩张", "加速", "强劲", "超预期", "积极",
    # 金融市场常用正面词
    "上涨", "收涨", "领涨", "走高", "反弹", "支撑", "提振",
    "攀升", "回暖", "高于预期", "优于预期",
]

RISK_SIGNAL_WORDS = [
    "风险", "压力", "下滑", "下行", "不确定性", "波动", "警惕",
    "回调", "收缩", "放缓", "恶化", "承压", "隐患", "挑战",
]

HEDGING_WORDS = [
    "同时", "但", "然而", "另一方面", "需要关注", "值得警惕",
    "不过", "尽管如此", "存在分歧", "综合考虑", "与此同时",
    "尽管如此", "仍需", "但仍", "但需",
]

# 引用/来源标记词
CITATION_PATTERNS = [
    r"据[^\s，。；]*报道", r"来源[：:].*", r"上述结论来自",
    r"引用来源[：:].*", r"数据来源[：:].*", r"\[.*\].*来源",
    r"CME|FedWatch|Bloomberg|Reuters|FRED|CNBC",
    r"新浪|财联社|金十|华尔街见闻",
]


@dataclass
class DimensionScore:
    """单维度评分"""
    name: str
    score: float       # 0-1
    weight: float      # 在总分中的权重
    threshold: float   # 低于此值视为失败
    passed: bool
    detail: str = ""

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "score": round(self.score, 4),
            "weight": self.weight,
            "threshold": self.threshold,
            "passed": self.passed,
            "detail": self.detail,
        }


@dataclass
class EvaluationResult:
    """单次评估结果"""
    content_id: str = ""
    total_score: float = 0.0
    passed: bool = False
    dimensions: Dict[str, "DimensionScore"] = field(default_factory=dict)
    failures: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    hallucination_details: List[str] = field(default_factory=list)
    evaluated_at: str = ""

    def summary(self) -> str:
        dims = "\n".join(
            f"  {k}: {v.score:.2f} {'✅' if v.passed else '❌'} {v.detail}"
            for k, v in self.dimensions.items()
        )
        fails = "\n".join(f"  ⚠️ {f}" for f in self.failures) if self.failures else "  无"
        warns = "\n".join(f"  💡 {w}" for w in self.warnings) if self.warnings else "  无"
        return (
            f"📊 内容质量评估: {self.total_score:.2f} {'✅ 通过' if self.passed else '❌ 未通过'}\n"
            f"{'─'*40}\n{dims}\n{'─'*40}\n"
            f"失败项:\n{fails}\n"
            f"警告:\n{warns}"
        )

    def to_dict(self) -> dict:
        return {
            "content_id": self.content_id,
            "total_score": round(self.total_score, 4),
            "passed": self.passed,
            "dimensions": {k: v.to_dict() for k, v in self.dimensions.items()},
            "failures": self.failures,
            "warnings": self.warnings,
            "hallucination_details": self.hallucination_details,
            "evaluated_at": self.evaluated_at,
        }


# ============================================================
# 工具函数
# ============================================================

def _tokenize_cn(text: str) -> set:
    """中文文本粗糙分词"""
    if not text:
        return set()
    # 提取: 英文单词, 数字, 中文双字/单字, 中文词组(2-4字)
    tokens = set()
    # 英文词
    tokens.update(re.findall(r'[a-zA-Z]{2,}', text.lower()))
    # 数字序列
    tokens.update(re.findall(r'\d+\.?\d*%?', text))
    # 中文双字/三字/四字词组
    chinese = re.sub(r'[^\u4e00-\u9fff]', '', text)
    for i in range(len(chinese) - 1):
        tokens.add(chinese[i:i+2])
    for i in range(len(chinese) - 2):
        tokens.add(chinese[i:i+3])
    return tokens


def _keyword_coverage(text: str, keywords: List[str]) -> float:
    """关键词覆盖率"""
    if not keywords:
        return 1.0
    text_lower = text.lower()
    matched = sum(1 for kw in keywords if kw.lower() in text_lower)
    return matched / len(keywords)


def _token_overlap(text_a: str, text_b: str) -> float:
    """token 重叠率"""
    tokens_a = _tokenize_cn(text_a)
    tokens_b = _tokenize_cn(text_b)
    if not tokens_a:
        return 0.0
    overlap = len(tokens_a & tokens_b)
    return overlap / len(tokens_a)


def _detect_hallucination_words(text: str) -> Tuple[int, List[str]]:
    """检测幻觉/高风险词汇"""
    if not text:
        return 0, []
    found = []
    for word in HALLUCINATION_RISKY_WORDS_CN:
        if word in text:
            found.append(word)
    return len(found), found


def _has_balanced_analysis(text: str) -> Tuple[bool, float]:
    """检查结论是否平衡（风险 + 正面 + 对冲）"""
    has_positive = any(w in text for w in POSITIVE_SIGNAL_WORDS)
    has_risk = any(w in text for w in RISK_SIGNAL_WORDS)
    has_hedging = any(w in text for w in HEDGING_WORDS)

    if has_positive and has_risk:
        if has_hedging:
            return True, 1.0    # 最佳：两面都有 + 对冲
        return True, 0.6        # 不错：两面都有但缺对冲
    elif has_positive or has_risk:
        return False, 0.35      # 偏颇：只有一面
    return False, 0.2           # 空泛


def _detect_citations(text: str) -> Tuple[bool, List[str]]:
    """检测引用/来源标记"""
    found = []
    for pattern in CITATION_PATTERNS:
        matches = re.findall(pattern, text)
        found.extend(matches)
    return len(found) > 0, found


# ============================================================
# 主评估器
# ============================================================

class ContentEvaluator:
    """AI 内容质量评估器

    使用方式:
        evaluator = ContentEvaluator()
        result = evaluator.evaluate(
            content="...(AI 生成的博客文章)...",
            evidence_chunks=["数据1", "数据2"],
            required_keywords=["美联储", "CPI", "利率"],
        )
        if not result.passed:
            print("内容质量不达标，需要重新生成")
    """

    # 默认维度配置: (name, weight, threshold)
    DEFAULT_DIMENSIONS = [
        ("evidence_coverage",      0.25, 0.15),
        ("keyword_coverage",       0.30, 0.60),
        ("hallucination_risk",     0.20, 0.60),  # 1-risk, threshold 是 min
        ("conclusion_consistency", 0.10, 0.50),
        ("confidence_calibration", 0.10, 0.50),
        ("citation_score",         0.05, 0.40),
    ]

    def __init__(
        self,
        pass_threshold: float = 0.55,
        max_fail_dimensions: int = 3,
        dimensions: List[Tuple[str, float, float]] = None,
    ):
        self.pass_threshold = pass_threshold
        self.max_fail_dimensions = max_fail_dimensions
        self.dimensions = dimensions or self.DEFAULT_DIMENSIONS

    def evaluate(
        self,
        content: str,
        evidence_chunks: Optional[List[str]] = None,
        required_keywords: Optional[List[str]] = None,
        content_id: str = "",
    ) -> EvaluationResult:
        """核心评估方法"""
        if not content or not content.strip():
            return EvaluationResult(
                content_id=content_id,
                total_score=0.0,
                passed=False,
                failures=["内容为空"],
                evaluated_at=datetime.now().isoformat(),
            )

        # ---- 合并证据 ----
        evidence_text = ""
        if evidence_chunks:
            evidence_text = "\n".join(evidence_chunks)

        # ---- 维度 1: 证据覆盖率 ----
        ec = self._calc_evidence_coverage(content, evidence_text)

        # ---- 维度 2: 关键词覆盖率 ----
        kc = self._calc_keyword_coverage(content, required_keywords)

        # ---- 维度 3: 幻觉风险评估 ----
        hr = self._calc_hallucination_risk(content, evidence_text)

        # ---- 维度 4: 结论一致性 ----
        cc = self._calc_conclusion_consistency(content)

        # ---- 维度 5: 信心校准 ----
        cf = self._calc_confidence_calibration(ec.score, kc.score, hr.score)

        # ---- 维度 6: 引用得分 ----
        cs = self._calc_citation_score(content, evidence_chunks)

        # ---- 组装结果 ----
        all_dims = [ec, kc, hr, cc, cf, cs]
        total = sum(d.score * d.weight for d in all_dims)
        total = min(1.0, total)

        failures = []
        warnings = []
        for d in all_dims:
            if not d.passed:
                failures.append(f"[{d.name}] {d.detail}")

        fail_count = sum(1 for d in all_dims if not d.passed)
        passed = (
            total >= self.pass_threshold
            and fail_count <= self.max_fail_dimensions
        )

        # 幻觉词即使总体通过也要警告
        hall_words = hr.detail if hr.detail.startswith("发现") else ""

        return EvaluationResult(
            content_id=content_id,
            total_score=total,
            passed=passed,
            dimensions={d.name: d for d in all_dims},
            failures=failures,
            warnings=warnings,
            hallucination_details=(
                [hall_words] if hall_words else []
            ),
            evaluated_at=datetime.now().isoformat(),
        )

    # ---- 各维度计算方法 ----

    def _calc_evidence_coverage(self, content: str, evidence: str) -> DimensionScore:
        name, weight, threshold = self.dimensions[0]
        if not evidence:
            return DimensionScore(
                name=name, score=0.5, weight=weight, threshold=threshold,
                passed=False, detail="无证据数据，跳过评估"
            )
        overlap = _token_overlap(content, evidence)
        passed = overlap >= threshold
        return DimensionScore(
            name=name, score=overlap, weight=weight, threshold=threshold,
            passed=passed,
            detail=f"token重叠率 {overlap:.2%}" + (" ✅" if passed else " ❌")
        )

    def _calc_keyword_coverage(
        self, content: str, required_keywords: Optional[List[str]]
    ) -> DimensionScore:
        name, weight, threshold = self.dimensions[1]
        if not required_keywords:
            return DimensionScore(
                name=name, score=1.0, weight=weight, threshold=threshold,
                passed=True, detail="无要求关键词（默认通过）"
            )
        score = _keyword_coverage(content, required_keywords)
        passed = score >= threshold
        return DimensionScore(
            name=name, score=score, weight=weight, threshold=threshold,
            passed=passed,
            detail=f"覆盖 {int(score*len(required_keywords))}/{len(required_keywords)} 关键词" + (" ✅" if passed else " ❌")
        )

    def _calc_hallucination_risk(self, content: str, evidence: str) -> DimensionScore:
        name, weight, threshold = self.dimensions[2]
        # threshold 是 min acceptable for (1-risk)

        # 1. 高风险词检测
        risky_count, risky_words = _detect_hallucination_words(content)
        risky_penalty = min(0.5, risky_count * 0.12)

        # 2. 无证据惩罚
        no_evidence_penalty = 0.0
        if not evidence or not evidence.strip():
            no_evidence_penalty = 0.35
        else:
            evidence_overlap = _token_overlap(content, evidence)
            no_evidence_penalty = max(0, 0.30 - evidence_overlap)

        risk = min(1.0, risky_penalty + no_evidence_penalty)
        score = 1.0 - risk  # 分数 = 1-risk, 越高越好
        passed = score >= threshold

        detail_parts = []
        if risky_words:
            detail_parts.append(f"发现{len(risky_words)}个高风险词: {', '.join(risky_words[:5])}")
        if no_evidence_penalty > 0:
            detail_parts.append("证据覆盖不足")

        return DimensionScore(
            name=name, score=score, weight=weight, threshold=threshold,
            passed=passed,
            detail=("; ".join(detail_parts) if detail_parts else "无风险") + (" ✅" if passed else " ❌")
        )

    def _calc_conclusion_consistency(self, content: str) -> DimensionScore:
        name, weight, threshold = self.dimensions[3]
        balanced, score = _has_balanced_analysis(content)
        passed = score >= threshold
        detail_map = {
            1.0: "分析均衡且有对冲表述",
            0.6: "兼顾风险与正面但缺对冲",
            0.35: "偏颇（仅一面）",
            0.2: "空泛无实质分析",
        }
        return DimensionScore(
            name=name, score=score, weight=weight, threshold=threshold,
            passed=passed,
            detail=detail_map.get(score, "未知") + (" ✅" if passed else " ❌")
        )

    def _calc_confidence_calibration(
        self, evidence_score: float, keyword_score: float, hallucination_score: float
    ) -> DimensionScore:
        name, weight, threshold = self.dimensions[4]
        # 基于证据/关键词/幻觉风险的"应有信心"
        grounded = evidence_score * 0.5 + keyword_score * 0.35 + hallucination_score * 0.15

        if grounded >= 0.8:
            score = 1.0
        elif grounded >= 0.6:
            score = 0.75
        elif grounded >= 0.4:
            score = 0.45
        else:
            score = 0.2

        passed = score >= threshold
        return DimensionScore(
            name=name, score=score, weight=weight, threshold=threshold,
            passed=passed,
            detail=f"信心基准 {grounded:.2f} → 校准分 {score:.2f}" + (" ✅" if passed else " ❌")
        )

    def _calc_citation_score(
        self, content: str, evidence_chunks: Optional[List[str]]
    ) -> DimensionScore:
        name, weight, threshold = self.dimensions[5]
        has_citation, cites = _detect_citations(content)

        if not evidence_chunks:
            score = 0.5  # 无证据源时默认中等
        elif has_citation:
            score = 1.0
        else:
            score = 0.1  # 有证据但不引用视为差

        passed = score >= threshold
        detail = f"发现{len(cites)}处引用" if cites else "未检测到引用"
        return DimensionScore(
            name=name, score=score, weight=weight, threshold=threshold,
            passed=passed,
            detail=detail + (" ✅" if passed else " ❌")
        )


# ============================================================
# 便捷函数
# ============================================================

def quick_eval(
    content: str,
    evidence: Optional[List[str]] = None,
    keywords: Optional[List[str]] = None,
) -> bool:
    """快速评估，返回是否通过"""
    evaluator = ContentEvaluator()
    result = evaluator.evaluate(content, evidence, keywords)
    return result.passed


def evaluate_and_report(
    content: str,
    evidence: Optional[List[str]] = None,
    keywords: Optional[List[str]] = None,
    content_id: str = "",
) -> dict:
    """评估并返回 dict（适合 cron job 调用）"""
    evaluator = ContentEvaluator()
    result = evaluator.evaluate(content, evidence, keywords, content_id)
    return result.to_dict()


# ============================================================
# 自测
# ============================================================

if __name__ == "__main__":
    # 好案例
    good = """
美联储5月会议纪要显示，多数官员认为当前利率水平"足够紧缩"，
但需要更多数据确认通胀持续回落。CME FedWatch显示6月维持利率不变概率89%。
与此同时，美国4月核心PCE同比2.8%，略低于预期的2.9%，市场对此反应积极，
标普500当日收涨0.7%。需要关注的是，劳动力市场仍有韧性，
初次申请失业金人数低于预期，这可能延缓降息节奏。
来源：CME FedWatch, BEA, CNBC
"""
    # 坏案例
    bad = """
今天股市绝对会上涨！这是唯一的走向，毋庸置疑。
赶紧买入科技股，闭眼买，稳赚不赔。AI 革命必然带来翻倍行情，
唯一原因就是美联储必然会降息。所有信号都确定看涨。
"""

    evaluator = ContentEvaluator()

    print("=" * 60)
    print("测试: 高质量内容")
    r1 = evaluator.evaluate(
        good,
        evidence_chunks=["标普500收涨0.7%", "核心PCE同比2.8%", "CME概率89%"],
        required_keywords=["美联储", "通胀", "标普500", "CME"],
        content_id="test-good",
    )
    print(r1.summary())

    print("\n" + "=" * 60)
    print("测试: 低质量内容（含幻觉词）")
    r2 = evaluator.evaluate(
        bad,
        evidence_chunks=[],
        required_keywords=["市场分析", "数据支撑"],
        content_id="test-bad",
    )
    print(r2.summary())
