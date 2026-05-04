#!/usr/bin/env python3
"""
Corpus2Skill 两阶段并行 SubAgent 演示脚本。

完整演示流程：
1. 编译阶段：按手册名分组 → 手册内聚类 → 生成 MANUAL_INDEX.json
2. 导航阶段：
   - Stage 1: 手册名关键词筛选
   - Stage 2: 每个匹配手册启动独立 SubAgent 并行导航
   - 结果汇总: LLM 合并各 SubAgent 答案生成综合答案

用法:
    python scripts/demo_parallel_subagent.py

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
from corpus2skill.navigator import NavigatorAgent, ManualMatcher

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# --- 测试查询（中文）---
TEST_QUERIES = [
    # 单手册匹配
    # "如何配置支付方式？",          # 应匹配"支付系统手册"
    # "域名解析到 Wix 怎么操作？",   # 应匹配"域名管理手册"
    # # 多手册匹配（触发并行 SubAgent）
    # "如何设置多语言网站？",         # 可能涉及域名+装修手册
    # "退款流程和支付失败怎么处理？",  # 可能涉及支付+客服手册
    # 跨手册综合查询
    "从域名配置到店铺上线的完整流程是什么？",  # 涉及多个手册
]


def _safe_asyncio_run(coro):
    """Windows 安全的 asyncio.run() 封装。"""
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    return asyncio.run(coro)


async def run_compile() -> Path:
    """在测试手册语料上运行编译流水线。"""
    corpus_dir = PROJECT_ROOT / "test_manuals"
    output_dir = PROJECT_ROOT / "test_output_parallel"

    logger.info("=" * 60)
    logger.info("阶段 1：编译手册语料（手册分组模式）")
    logger.info("=" * 60)

    config = CompileConfig(
        input_dir=corpus_dir,
        output_dir=output_dir,
        group_by_manual=True,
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


def test_manual_matching(output_dir: Path):
    """测试手册关键词匹配。"""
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


async def run_parallel_queries(output_dir: Path):
    """使用并行 SubAgent 模式运行两阶段导航查询。"""
    logger.info("\n" + "=" * 60)
    logger.info("阶段 2：两阶段并行 SubAgent 导航查询")
    logger.info("=" * 60)

    config = ServeConfig(
        skills_dir=output_dir / "skills",
        output_dir=output_dir,
        llm_base_url=os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1"),
        llm_api_key=os.environ.get("LLM_API_KEY", "ollama"),
        llm_model=os.environ.get("LLM_MODEL", "qwen2.5:7b"),
        max_turns=8,
        tool_strategy="react",
        manual_keyword_match=True,
        manual_match_threshold=0.15,
        max_manuals_to_navigate=3,      # 最大匹配手册数/SubAgent数
        subagent_parallel=True,          # 启用并行 SubAgent
        aggregation_strategy="llm_merge", # LLM 合并汇总
    )

    agent = NavigatorAgent(config)
    results = []

    try:
        for i, query in enumerate(TEST_QUERIES):
            logger.info(f"\n{'='*40}")
            logger.info(f"查询 {i+1}/{len(TEST_QUERIES)}: {query}")
            logger.info(f"{'='*40}")

            result = await agent.answer_query(query)

            logger.info(f"\n📝 综合回答: {result['answer'][:300]}...")
            logger.info(f"\n📊 统计:")
            logger.info(f"   SubAgent 数: {result.get('num_subagents', 1)}")
            logger.info(f"   匹配手册: {result.get('matched_manuals', [])}")
            logger.info(f"   检索文档: {result['documents_retrieved']}")
            logger.info(f"   耗时: {result['elapsed']:.1f}s")

            # 显示各 SubAgent 详情
            if result.get('subagent_results'):
                logger.info(f"\n📋 SubAgent 详情:")
                for sa in result['subagent_results']:
                    logger.info(f"   [{sa['manual_name']}] "
                               f"{sa['turns']} 轮, "
                               f"{len(sa['documents_retrieved'])} 个文档, "
                               f"分数={sa.get('match_score', 0):.3f}, "
                               f"耗时={sa.get('elapsed', 0):.1f}s")

            results.append({
                "query": query,
                "answer": result["answer"],
                "num_subagents": result.get("num_subagents", 1),
                "matched_manuals": result.get("matched_manuals", []),
                "documents_retrieved": result["documents_retrieved"],
                "subagent_details": [
                    {
                        "manual_name": sa["manual_name"],
                        "turns": sa["turns"],
                        "documents_retrieved": sa["documents_retrieved"],
                        "match_score": sa.get("match_score", 0),
                        "elapsed": sa.get("elapsed", 0),
                    }
                    for sa in result.get("subagent_results", [])
                ],
                "elapsed": result["elapsed"],
            })
    finally:
        await agent.close()

    # 保存结果
    results_path = output_dir / "parallel_subagent_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    logger.info(f"\n结果已保存到 {results_path}")

    return results


async def run_comparison(output_dir: Path):
    """比较并行 vs 串行模式的性能。"""
    logger.info("\n" + "=" * 60)
    logger.info("性能对比：并行 SubAgent vs 串行单一 Agent")
    logger.info("=" * 60)

    # 测试查询（选择可能匹配多手册的查询）
    comparison_queries = [
        "从域名配置到店铺上线的完整流程是什么？",
        "如何设置多语言网站？",
    ]

    comparison_results = {}

    for mode_name, parallel_flag in [("并行 SubAgent", True), ("串行单一 Agent", False)]:
        config = ServeConfig(
            skills_dir=output_dir / "skills",
            output_dir=output_dir,
            llm_base_url=os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1"),
            llm_api_key=os.environ.get("LLM_API_KEY", "ollama"),
            llm_model=os.environ.get("LLM_MODEL", "qwen2.5:7b"),
            max_turns=8,
            tool_strategy="react",
            manual_keyword_match=True,
            manual_match_threshold=0.15,
            max_manuals_to_navigate=3,
            subagent_parallel=parallel_flag,
            aggregation_strategy="llm_merge",
        )

        agent = NavigatorAgent(config)
        mode_results = []

        try:
            for query in comparison_queries:
                result = await agent.answer_query(query)
                mode_results.append({
                    "query": query,
                    "elapsed": result["elapsed"],
                    "num_subagents": result.get("num_subagents", 1),
                    "matched_manuals": result.get("matched_manuals", []),
                })
        finally:
            await agent.close()

        comparison_results[mode_name] = mode_results

    # 打印对比结果
    logger.info("\n" + "=" * 60)
    logger.info("对比结果")
    logger.info("=" * 60)

    for mode_name, mode_results in comparison_results.items():
        logger.info(f"\n{mode_name}:")
        for r in mode_results:
            logger.info(f"  查询: {r['query']}")
            logger.info(f"    耗时: {r['elapsed']:.1f}s, "
                       f"匹配手册: {r['matched_manuals']}, "
                       f"SubAgent数: {r['num_subagents']}")

    return comparison_results


async def main():
    """主入口。"""
    logger.info("🧭 Corpus2Skill 两阶段并行 SubAgent 演示")
    logger.info("")

    # 阶段1：编译
    output_dir = await run_compile()

    # 检查手册索引
    inspect_manual_index(output_dir)

    # 测试 Stage 1 手册匹配
    test_manual_matching(output_dir)

    # 阶段2：并行 SubAgent 查询
    results = await run_parallel_queries(output_dir)

    # 性能对比
    await run_comparison(output_dir)

    # 汇总
    logger.info("\n" + "=" * 60)
    logger.info("汇总")
    logger.info("=" * 60)
    logger.info(f"总查询数: {len(results)}")
    avg_time = sum(r['elapsed'] for r in results) / len(results) if results else 0
    logger.info(f"平均耗时: {avg_time:.1f}s")

    total_subagents = sum(r.get('num_subagents', 1) for r in results)
    logger.info(f"总 SubAgent 调用数: {total_subagents}")

    # 手册匹配统计
    matched_counts = {}
    for r in results:
        for m in r.get('matched_manuals', []):
            matched_counts[m] = matched_counts.get(m, 0) + 1
    logger.info(f"手册匹配分布: {matched_counts}")
    logger.info(f"输出目录: {output_dir}")


if __name__ == "__main__":
    _safe_asyncio_run(main())
