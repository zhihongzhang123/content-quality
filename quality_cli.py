#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
内容质量评估 CLI — 供 cron job 调用

用法:
    # 评估文本
    echo "$CONTENT" | python3 quality_cli.py eval --keywords "美联储,CPI,利率"
    python3 quality_cli.py eval --file /tmp/article.md --keywords "标普500,VIX"

    # 缓存操作
    python3 quality_cli.py cache-get --namespace pulse-daily --data '{"sp500":5320}'
    python3 quality_cli.py cache-put --namespace pulse-daily --data '{"sp500":5320}' --value "$content"
    python3 quality_cli.py cache-stats
    python3 quality_cli.py cache-prune

    # 管道模式：评估 stdin 文本
    cat /tmp/blog-content.md | python3 quality_cli.py pipe --keywords "美联储,通胀"
"""

import os
import sys
import json
import argparse
from pathlib import Path

# 添加父目录到 path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluator import ContentEvaluator, evaluate_and_report
from cache import AICache


def cmd_eval(args):
    """评估文本质量"""
    if args.file:
        with open(args.file, 'r', encoding='utf-8') as f:
            content = f.read()
    elif not sys.stdin.isatty():
        content = sys.stdin.read()
    else:
        print("❌ 需要提供文本: --file <path> 或 stdin 管道", file=sys.stderr)
        sys.exit(1)

    keywords = [k.strip() for k in args.keywords.split(",")] if args.keywords else None

    # 读取证据文件
    evidence = None
    if args.evidence_file:
        with open(args.evidence_file, 'r', encoding='utf-8') as f:
            evidence = json.load(f)
        if isinstance(evidence, dict):
            evidence = evidence.get("sections") or evidence.get("data") or list(evidence.values())

    evaluator = ContentEvaluator(
        pass_threshold=args.pass_threshold,
        max_fail_dimensions=args.max_fail,
    )
    result = evaluator.evaluate(content, evidence, keywords, args.id or "cli")

    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(result.summary())

    sys.exit(0 if result.passed else 1)


def cmd_pipe(args):
    """管道模式：stdin → 评估 → 输出结果"""
    content = sys.stdin.read()
    keywords = [k.strip() for k in args.keywords.split(",")] if args.keywords else None

    evidence = None
    if args.evidence_file:
        with open(args.evidence_file, 'r', encoding='utf-8') as f:
            evidence = json.load(f)
        if isinstance(evidence, dict):
            evidence = evidence.get("sections") or evidence.get("data") or list(evidence.values())

    evaluator = ContentEvaluator()
    result = evaluator.evaluate(content, evidence, keywords, "pipe")

    # 输出 JSON + 退出码
    output = {"passed": result.passed, "score": result.total_score, "failures": result.failures}
    print(json.dumps(output, ensure_ascii=False))

    if result.passed:
        # 通过：输出原内容到 stdout
        print(content)
        sys.exit(0)
    else:
        sys.exit(1)


def cmd_cache_get(args):
    """缓存查询"""
    cache = AICache()
    data = json.loads(args.data) if args.data else {}
    context = json.loads(args.context) if args.context else {}
    result = cache.get(args.namespace, context, data)
    if result:
        print(json.dumps({"hit": True, "content": result}, ensure_ascii=False))
        sys.exit(0)
    else:
        print(json.dumps({"hit": False}, ensure_ascii=False))
        sys.exit(1)


def cmd_cache_put(args):
    """缓存写入"""
    cache = AICache()
    data = json.loads(args.data) if args.data else {}
    context = json.loads(args.context) if args.context else {}

    if args.value_file:
        with open(args.value_file, 'r', encoding='utf-8') as f:
            value = f.read()
    elif not sys.stdin.isatty():
        value = sys.stdin.read().strip()
    else:
        value = args.value

    cache.put(args.namespace, context, data, value, ttl_hours=args.ttl)
    print(json.dumps({"ok": True, "ttl_hours": args.ttl}, ensure_ascii=False))


def cmd_cache_stats(args):
    """缓存统计"""
    cache = AICache()
    print(json.dumps(cache.stats(), ensure_ascii=False, indent=2))


def cmd_cache_prune(args):
    """清理过期缓存"""
    cache = AICache()
    n = cache.prune_expired()
    print(f"清理 {n} 条过期缓存")


def cmd_cache_invalidate(args):
    """使命名空间缓存失效"""
    cache = AICache()
    cache.invalidate(args.namespace)
    print(f"命名空间 '{args.namespace}' 缓存已失效")


def main():
    parser = argparse.ArgumentParser(description="内容质量工具 CLI")
    sub = parser.add_subparsers(dest="command")

    # eval
    p_eval = sub.add_parser("eval", help="评估文本质量")
    p_eval.add_argument("--file", help="文本文件路径")
    p_eval.add_argument("--keywords", help="必须覆盖的关键词，逗号分隔")
    p_eval.add_argument("--evidence-file", help="证据 JSON 文件")
    p_eval.add_argument("--id", help="内容标识")
    p_eval.add_argument("--pass-threshold", type=float, default=0.55, help="通过阈值 (默认0.55)")
    p_eval.add_argument("--max-fail", type=int, default=3, help="最大失败维度数 (默认3)")
    p_eval.add_argument("--json", action="store_true", help="JSON 输出")

    # pipe
    p_pipe = sub.add_parser("pipe", help="管道模式")
    p_pipe.add_argument("--keywords", help="必须覆盖的关键词")
    p_pipe.add_argument("--evidence-file", help="证据 JSON 文件")

    # cache-get
    p_cg = sub.add_parser("cache-get", help="查询缓存")
    p_cg.add_argument("--namespace", required=True, help="缓存命名空间")
    p_cg.add_argument("--context", default="{}", help="上下文 JSON")
    p_cg.add_argument("--data", default="{}", help="数据快照 JSON")

    # cache-put
    p_cp = sub.add_parser("cache-put", help="写入缓存")
    p_cp.add_argument("--namespace", required=True, help="缓存命名空间")
    p_cp.add_argument("--context", default="{}", help="上下文 JSON")
    p_cp.add_argument("--data", default="{}", help="数据快照 JSON")
    p_cp.add_argument("--value", help="缓存内容")
    p_cp.add_argument("--value-file", help="缓存内容文件")
    p_cp.add_argument("--ttl", type=float, default=6.0, help="TTL (小时)")

    # cache-stats
    sub.add_parser("cache-stats", help="缓存统计")

    # cache-prune
    sub.add_parser("cache-prune", help="清理过期缓存")

    # cache-invalidate
    p_ci = sub.add_parser("cache-invalidate", help="失效命名空间缓存")
    p_ci.add_argument("--namespace", required=True, help="缓存命名空间")

    args = parser.parse_args()

    if args.command == "eval":
        cmd_eval(args)
    elif args.command == "pipe":
        cmd_pipe(args)
    elif args.command == "cache-get":
        cmd_cache_get(args)
    elif args.command == "cache-put":
        cmd_cache_put(args)
    elif args.command == "cache-stats":
        cmd_cache_stats(args)
    elif args.command == "cache-prune":
        cmd_cache_prune(args)
    elif args.command == "cache-invalidate":
        cmd_cache_invalidate(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
