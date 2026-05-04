#!/usr/bin/env python3
"""
Corpus2Skill 手册模式演示脚本。

演示两阶段导航架构：
1. 编译阶段：按手册名分组 → 手册内聚类 → 生成 MANUAL_INDEX.json
2. 导航阶段：Stage 1 手册名关键词筛选 → Stage 2 手册内导航

用法:
    python scripts/demo_manual.py

前置条件:
    - 运行中的 OpenAI 兼容 LLM 服务器（如 Ollama 运行 qwen2.5:7b）
    - 已安装 scikit-learn, numpy, scipy, aiohttp

环境变量:
    LLM_API_KEY - API 密钥（默认: "ollama" 用于本地 Ollama）
    LLM_BASE_URL - API 基础 URL（默认: "http://localhost:11434/v1"）
    LLM_MODEL - 模型名称（默认: "qwen2.5:7b"）
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from corpus2skill.config import CompileConfig, ServeConfig
from corpus2skill.compile import compile_corpus
from corpus2skill.navigator import NavigatorAgent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# --- 测试查询（中文）---
TEST_QUERIES = [
    # 应该匹配"支付系统手册"
    "如何配置支付方式？",
    "退款流程是怎样的？",
    "支付被拒怎么办？",
    # 应该匹配"域名管理手册"
    "如何将域名解析到 Wix？",
    "怎样转移域名到 Wix？",
    "DNS 记录怎么设置？",
    # 应该匹配"店铺装修手册"
    "如何修改店铺页面布局？",
    "怎么更换网站主题？",
    # 跨手册查询
    "如何设置多语言网站？",  # 可能涉及域名子域名 + 装修主题
]


def _safe_asyncio_run(coro):
    """Windows 安全的 asyncio.run() 封装。"""
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    return asyncio.run(coro)


async def run_compile() -> Path:
    """在测试手册语料上运行编译流水线。"""
    corpus_dir = PROJECT_ROOT / "test_manuals"
    output_dir = PROJECT_ROOT / "test_output_manuals"

    logger.info("=" * 60)
    logger.info("阶段 1：编译手册语料（手册分组模式）")
    logger.info("=" * 60)

    config = CompileConfig(
        input_dir=corpus_dir,
        output_dir=output_dir,
        group_by_manual=True,     # 启用手册分组模式！
        branching_ratio=4,
        max_top_clusters=4,
        min_cluster_size=2,
        embed_backend="tfidf",
        embed_dim=64,
        language="chinese",
        llm_base_url=os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1"),
        llm_api_key=os.environ.get("LLM_API_KEY", "ollama"),
        llm_model=os.environ.get("LLM_MODEL", "qwen2.5:7b"),
        llm_max_concurrent=8,
    )

    skills_dir = await compile_corpus(config)
    return output_dir


def inspect_manual_index(output_dir: Path):
    """打印手册索引内容。"""
    logger.info("\n" + "=" * 60)
    logger.info("手册索引 (MANUAL_INDEX.json) 检查")
    logger.info("=" * 60)

    index_path = output_dir / "MANUAL_INDEX.json"
    if not index_path.exists():
        logger.warning(f"手册索引未找到: {index_path}")
        return

    with open(index_path, "r", encoding="utf-8") as f:
        manual_index = json.load(f)

    for manual_name, info in manual_index.items():
        logger.info(f"\n📚 手册: {manual_name}")
        logger.info(f"   文档数: {info['num_documents']}")
        logger.info(f"   关键词: {', '.join(info['keywords'][:15])}")
        logger.info(f"   技能目录: {info.get('skill_dir', 'N/A')}")
        logger.info(f"   标题样本: {', '.join(info.get('titles_sample', [])[:5])}")


def test_manual_matching(output_dir: Path):
    """测试手册关键词匹配。"""
    from corpus2skill.navigator import ManualMatcher

    logger.info("\n" + "=" * 60)
    logger.info("Stage 1 手册匹配测试")
    logger.info("=" * 60)

    index_path = output_dir / "MANUAL_INDEX.json"
    if not index_path.exists():
        logger.warning("手册索引未找到，跳过匹配测试")
        return

    with open(index_path, "r", encoding="utf-8") as f:
        manual_index = json.load(f)

    matcher = ManualMatcher(manual_index, threshold=0.15)

    for query in TEST_QUERIES:
        matched = matcher.match(query)
        logger.info(f"\n查询: {query}")
        if matched:
            for name, score in matched:
                logger.info(f"  → 匹配手册: [{name}] 分数: {score:.3f}")
        else:
            logger.info("  → 未匹配到任何手册")


async def run_queries(output_dir: Path):
    """对编译后的技能树运行两阶段导航查询。"""
    logger.info("\n" + "=" * 60)
    logger.info("阶段 2：两阶段导航查询")
    logger.info("=" * 60)

    config = ServeConfig(
        skills_dir=output_dir / "skills",
        output_dir=output_dir,
        llm_base_url=os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1"),
        llm_api_key=os.environ.get("LLM_API_KEY", "ollama"),
        llm_model=os.environ.get("LLM_MODEL", "qwen2.5:7b"),
        max_turns=8,
        tool_strategy="react",
        manual_keyword_match=True,     # 启用 Stage 1 手册筛选
        manual_match_threshold=0.15,
        max_manuals_to_navigate=3,
    )

    agent = NavigatorAgent(config)
    results = []

    try:
        for i, query in enumerate(TEST_QUERIES):
            logger.info(f"\n--- 查询 {i+1}/{len(TEST_QUERIES)} ---")
            logger.info(f"问: {query}")

            result = await agent.answer_query(query)

            logger.info(f"答: {result['answer'][:200]}...")
            logger.info(f"   轮次: {result['turns']}, "
                       f"匹配手册: {result.get('matched_manuals', [])}, "
                       f"文档: {result['documents_retrieved']}, "
                       f"耗时: {result['elapsed']:.1f}s")

            results.append({
                "query": query,
                "answer": result["answer"],
                "turns": result["turns"],
                "strategy": result["strategy"],
                "matched_manuals": result.get("matched_manuals", []),
                "documents_retrieved": result["documents_retrieved"],
                "input_tokens": result["input_tokens"],
                "output_tokens": result["output_tokens"],
                "elapsed": result["elapsed"],
            })
    finally:
        await agent.close()

    # 保存结果
    results_path = output_dir / "manual_query_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    logger.info(f"\n结果已保存到 {results_path}")

    return results


async def main():
    """主入口。"""
    logger.info("🧭 Corpus2Skill 手册模式演示 - 两阶段导航")
    logger.info("")

    # 阶段1：编译
    output_dir = await run_compile()

    # 检查手册索引
    inspect_manual_index(output_dir)

    # 测试 Stage 1 手册匹配
    test_manual_matching(output_dir)

    # 阶段2：查询
    results = await run_queries(output_dir)

    # 汇总
    logger.info("\n" + "=" * 60)
    logger.info("汇总")
    logger.info("=" * 60)
    logger.info(f"总查询数: {len(results)}")
    avg_turns = sum(r['turns'] for r in results) / len(results) if results else 0
    avg_time = sum(r['elapsed'] for r in results) / len(results) if results else 0
    logger.info(f"平均轮次: {avg_turns:.1f}")
    logger.info(f"平均耗时: {avg_time:.1f}s")

    # 手册匹配统计
    matched_counts = {}
    for r in results:
        for m in r.get('matched_manuals', []):
            matched_counts[m] = matched_counts.get(m, 0) + 1
    logger.info(f"手册匹配分布: {matched_counts}")
    logger.info(f"输出目录: {output_dir}")


if __name__ == "__main__":
    _safe_asyncio_run(main())
