#!/usr/bin/env python3
"""
Corpus2Skill 端到端演示/测试脚本。

本脚本演示完整流程：
1. 将测试语料编译为可导航的技能树
2. 使用导航代理运行测试查询
3. 展示结果

用法:
    python scripts/demo.py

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
    "如何将我的企业类型从个体工商户变更为有限责任公司？",
    "我想更改在线课程的货币，应该怎么做？",
    "Wix 支付支持哪些支付方式？",
    "如何在 Wix 上设置餐厅菜单？",
    "怎样提升网站的 SEO 排名？",
    "如果支付因涉嫌欺诈被拒绝，我应该怎么做？",
    "如何将现有域名连接到我的 Wix 网站？",
    "如何设置免运费策略？",
    "怎样创建会员区域？",
    "如何处理客户退货？",
]


def _safe_asyncio_run(coro):
    """Windows 安全的 asyncio.run() 封装。

    解决 Windows 上 aiohttp 的 ProactorEventLoop 关闭时报错：
    RuntimeError: Event loop is closed

    根因：asyncio.run() 结束后关闭事件循环，但 aiohttp.ClientSession
    的 __del__ 可能还在尝试清理连接。
    """
    if sys.platform == "win32":
        # Windows: 使用 SelectorEventLoop 替代 ProactorEventLoop
        # （Python 3.8+ 默认用 ProactorEventLoop，它和 aiohttp 配合有 bug）
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    return asyncio.run(coro)


async def run_compile() -> Path:
    """在测试语料上运行编译流水线。"""
    corpus_dir = PROJECT_ROOT / "test_corpus_zh"
    output_dir = PROJECT_ROOT / "test_output_zh"

    logger.info("=" * 60)
    logger.info("阶段 1：编译测试语料")
    logger.info("=" * 60)

    config = CompileConfig(
        input_dir=corpus_dir,
        output_dir=output_dir,
        branching_ratio=4,        # 测试语料较小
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


async def run_queries(output_dir: Path):
    """对编译后的技能树运行测试查询。"""
    logger.info("\n" + "=" * 60)
    logger.info("阶段 2：运行导航查询")
    logger.info("=" * 60)

    config = ServeConfig(
        skills_dir=output_dir / "skills",
        output_dir=output_dir,
        llm_base_url=os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1"),
        llm_api_key=os.environ.get("LLM_API_KEY", "ollama"),
        llm_model=os.environ.get("LLM_MODEL", "qwen2.5:7b"),
        max_turns=8,
        tool_strategy="react",    # 推荐国产 API 使用 react 策略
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
                       f"文档: {result['documents_retrieved']}, "
                       f"耗时: {result['elapsed']:.1f}s")

            results.append({
                "query": query,
                "answer": result["answer"],
                "turns": result["turns"],
                "strategy": result["strategy"],
                "documents_retrieved": result["documents_retrieved"],
                "input_tokens": result["input_tokens"],
                "output_tokens": result["output_tokens"],
                "elapsed": result["elapsed"],
            })
    finally:
        await agent.close()

    # 保存结果
    results_path = output_dir / "query_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    logger.info(f"\n结果已保存到 {results_path}")

    return results


def inspect_skill_tree(output_dir: Path):
    """打印技能树结构以供检查。"""
    logger.info("\n" + "=" * 60)
    logger.info("技能树检查")
    logger.info("=" * 60)

    skills_dir = output_dir / "skills"
    if not skills_dir.exists():
        logger.warning(f"技能目录未找到: {skills_dir}")
        return

    for skill_dir in sorted(skills_dir.iterdir()):
        if not skill_dir.is_dir():
            continue
        skill_md = skill_dir / "SKILL.md"
        if skill_md.exists():
            logger.info(f"\n📁 {skill_dir.name}/")
            content = skill_md.read_text(encoding="utf-8")
            for line in content.split("\n"):
                if line.strip() and not line.startswith("---"):
                    logger.info(f"   {line.rstrip()}")

        # 显示子目录
        for sub in sorted(skill_dir.iterdir()):
            if sub.is_dir():
                index_md = sub / "INDEX.md"
                if index_md.exists():
                    logger.info(f"\n   📂 {sub.name}/")
                    content = index_md.read_text(encoding="utf-8")
                    for line in content.split("\n"):
                        if line.strip() and not line.startswith("---"):
                            logger.info(f"      {line.rstrip()}")


async def main():
    """主入口。"""
    logger.info("🧭 Corpus2Skill 中文演示 - 不要检索，导航！")
    logger.info("")

    # 阶段1：编译
    output_dir = await run_compile()

    # 检查树结构
    inspect_skill_tree(output_dir)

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
    logger.info(f"输出目录: {output_dir}")


if __name__ == "__main__":
    _safe_asyncio_run(main())
