#!/usr/bin/env python3
"""
End-to-end demo/test script for Corpus2Skill.

This script demonstrates the full pipeline:
1. Compile a test corpus into a navigable skill tree
2. Run test queries using the navigation agent
3. Display results

Usage:
    python scripts/demo.py

Prerequisites:
    - An OpenAI-compatible LLM server running (e.g., Ollama with qwen2.5:7b)
    - scikit-learn, numpy, scipy, aiohttp installed

Environment Variables:
    LLM_API_KEY - API key (default: "ollama" for local Ollama)
    LLM_BASE_URL - API base URL (default: "http://localhost:11434/v1")
    LLM_MODEL - Model name (default: "qwen2.5:7b")
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path

# Add project root to path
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

# --- Test Queries ---
TEST_QUERIES = [
    "How do I switch my business type from sole proprietorship to LLC?",
    "I want to change the currency for my online course. How do I do that?",
    "What payment methods does Wix Payments support?",
    "How do I set up my restaurant menu on Wix?",
    "How can I improve my website's SEO ranking?",
    "What should I do if a payment is declined due to suspected fraud?",
    "How do I connect my existing domain to my Wix site?",
]


async def run_compile() -> Path:
    """Run the compilation pipeline on the test corpus."""
    corpus_dir = PROJECT_ROOT / "test_corpus"
    output_dir = PROJECT_ROOT / "test_output"

    logger.info("=" * 60)
    logger.info("PHASE 1: Compiling test corpus")
    logger.info("=" * 60)

    config = CompileConfig(
        input_dir=corpus_dir,
        output_dir=output_dir,
        branching_ratio=4,        # Smaller for test corpus
        max_top_clusters=4,
        min_cluster_size=2,
        embed_backend="tfidf",
        embed_dim=64,
        llm_base_url=os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1"),
        llm_api_key=os.environ.get("LLM_API_KEY", "ollama"),
        llm_model=os.environ.get("LLM_MODEL", "qwen2.5:7b"),
        llm_max_concurrent=8,
    )

    skills_dir = await compile_corpus(config)
    return output_dir


async def run_queries(output_dir: Path):
    """Run test queries against the compiled skill tree."""
    logger.info("\n" + "=" * 60)
    logger.info("PHASE 2: Running navigation queries")
    logger.info("=" * 60)

    config = ServeConfig(
        skills_dir=output_dir / "skills",
        output_dir=output_dir,
        llm_base_url=os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1"),
        llm_api_key=os.environ.get("LLM_API_KEY", "ollama"),
        llm_model=os.environ.get("LLM_MODEL", "qwen2.5:7b"),
        max_turns=8,
    )

    agent = NavigatorAgent(config)
    results = []

    try:
        for i, query in enumerate(TEST_QUERIES):
            logger.info(f"\n--- Query {i+1}/{len(TEST_QUERIES)} ---")
            logger.info(f"Q: {query}")

            result = await agent.answer_query(query)

            logger.info(f"A: {result['answer'][:200]}...")
            logger.info(f"   Turns: {result['turns']}, "
                       f"Docs: {result['documents_retrieved']}, "
                       f"Time: {result['elapsed']:.1f}s")

            results.append({
                "query": query,
                "answer": result["answer"],
                "turns": result["turns"],
                "documents_retrieved": result["documents_retrieved"],
                "input_tokens": result["input_tokens"],
                "output_tokens": result["output_tokens"],
                "elapsed": result["elapsed"],
            })
    finally:
        await agent.close()

    # Save results
    results_path = output_dir / "query_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    logger.info(f"\nResults saved to {results_path}")

    return results


def inspect_skill_tree(output_dir: Path):
    """Print the skill tree structure for inspection."""
    logger.info("\n" + "=" * 60)
    logger.info("SKILL TREE INSPECTION")
    logger.info("=" * 60)

    skills_dir = output_dir / "skills"
    if not skills_dir.exists():
        logger.warning(f"Skills directory not found: {skills_dir}")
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

        # Show sub-directories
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
    """Main entry point."""
    logger.info("🧭 Corpus2Skill Demo - Don't Retrieve, Navigate!")
    logger.info("")

    # Phase 1: Compile
    output_dir = await run_compile()

    # Inspect the tree
    inspect_skill_tree(output_dir)

    # Phase 2: Query
    results = await run_queries(output_dir)

    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Total queries: {len(results)}")
    avg_turns = sum(r['turns'] for r in results) / len(results) if results else 0
    avg_time = sum(r['elapsed'] for r in results) / len(results) if results else 0
    logger.info(f"Average turns: {avg_turns:.1f}")
    logger.info(f"Average time: {avg_time:.1f}s")
    logger.info(f"Output directory: {output_dir}")


if __name__ == "__main__":
    asyncio.run(main())
