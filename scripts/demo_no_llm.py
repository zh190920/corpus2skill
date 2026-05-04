#!/usr/bin/env python3
"""
Corpus2Skill 离线演示/测试脚本。

本脚本无需 LLM 服务器即可测试编译流水线。
它使用模拟摘要代替真实的 LLM 生成，让你可以验证聚类和技能树构建是否正常工作。

用法:
    python scripts/demo_no_llm.py
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from corpus2skill.loader import Document, load_documents
from corpus2skill.embedder import create_embed_backend
from corpus2skill.clustering import HierarchicalClusterer
from corpus2skill.skill_builder import SkillBuilder

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def mock_summarize(nodes, documents):
    """为聚类节点生成模拟摘要（无需 LLM）。"""
    doc_map = {d.doc_id: d for d in documents}

    def _summarize_node(node, level=0):
        if node.doc_ids:
            titles = [doc_map[did].title for did in node.doc_ids if did in doc_map]
            node.summary = f"文档主题: {', '.join(titles[:5])}"
            node.label = _make_label(titles[0] if titles else "group")
        elif node.children:
            for child in node.children:
                _summarize_node(child, level + 1)
            child_labels = [c.label or "unnamed" for c in node.children]
            node.summary = f"主题集合: {', '.join(child_labels[:5])}"
            node.label = _make_label(child_labels[0] if child_labels else "group")

    for node in nodes:
        _summarize_node(node)


def _make_label(title: str) -> str:
    """从标题创建简单的文件系统安全标签。支持中文标题。"""
    import re
    # 尝试使用拼音库转换中文
    try:
        from pypinyin import lazy_pinyin
        label = "-".join(lazy_pinyin(title))
    except ImportError:
        # 如果没有 pypinyin，使用简单的编号
        label = title.lower()
    
    label = re.sub(r"[^a-z0-9\s\-]", "", label)
    label = re.sub(r"[\s]+", "-", label)
    label = re.sub(r"-{2,}", "-", label)
    label = label.strip("-")[:40]
    return label or "unnamed"


async def main():
    """运行离线演示（无需 LLM）。"""
    logger.info("🧭 Corpus2Skill 离线中文演示（无需 LLM）")
    logger.info("")

    corpus_dir = PROJECT_ROOT / "test_corpus_zh"
    output_dir = PROJECT_ROOT / "test_output_zh_no_llm"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 步骤1：加载文档
    logger.info("\n[1/4] 加载文档...")
    documents = load_documents(corpus_dir)
    logger.info(f"  已加载 {len(documents)} 个文档:")
    for doc in documents:
        logger.info(f"    - {doc.doc_id}: {doc.title} ({len(doc.content)} 字符)")

    # 步骤2：嵌入
    logger.info("\n[2/4] 嵌入文档...")
    embed_backend = create_embed_backend("tfidf", embed_dim=64, language="chinese")
    texts = [f"{d.title}\n{d.content}" for d in documents]
    embeddings = await embed_backend.embed(texts)
    logger.info(f"  嵌入形状: {embeddings.shape}")

    # 步骤3：聚类
    logger.info("\n[3/4] 层次聚类...")
    doc_ids = [d.doc_id for d in documents]
    doc_contents = [d.content for d in documents]
    clusterer = HierarchicalClusterer(
        branching_ratio=3,
        max_top_clusters=4,
        min_cluster_size=2,
    )
    roots = clusterer.cluster(doc_ids, embeddings, doc_contents)
    logger.info(f"  创建了 {len(roots)} 个顶层技能")

    # 模拟摘要
    mock_summarize(roots, documents)

    # 步骤4：构建技能树
    logger.info("\n[4/4] 构建技能树...")
    doc_summaries = {d.doc_id: d.title for d in documents}
    builder = SkillBuilder(
        output_dir=output_dir,
        doc_summaries=doc_summaries,
    )
    skills_dir = builder.build(roots, documents)

    # 检查树结构
    logger.info("\n" + "=" * 60)
    logger.info("技能树结构")
    logger.info("=" * 60)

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

        for sub in sorted(skill_dir.iterdir()):
            if sub.is_dir():
                index_md = sub / "INDEX.md"
                if index_md.exists():
                    logger.info(f"\n   📂 {sub.name}/")
                    content = index_md.read_text(encoding="utf-8")
                    for line in content.split("\n"):
                        if line.strip() and not line.startswith("---"):
                            logger.info(f"      {line.rstrip()}")

                for leaf in sorted(sub.iterdir()):
                    if leaf.is_dir():
                        leaf_md = leaf / "INDEX.md"
                        if leaf_md.exists():
                            logger.info(f"\n      📄 {leaf.name}/INDEX.md")
                            content = leaf_md.read_text(encoding="utf-8")
                            for line in content.split("\n"):
                                if line.strip() and not line.startswith("---"):
                                    logger.info(f"         {line.rstrip()}")

    # 测试文档检索
    logger.info("\n" + "=" * 60)
    logger.info("文档检索测试")
    logger.info("=" * 60)

    docs_path = output_dir / "documents.json"
    if docs_path.exists():
        with open(docs_path, "r", encoding="utf-8") as f:
            doc_store = json.load(f)
        logger.info(f"  文档存储: {len(doc_store)} 个文档")

        # 检索示例文档
        sample_id = list(doc_store.keys())[0]
        doc = doc_store[sample_id]
        logger.info(f"\n  示例文档 ({sample_id}):")
        logger.info(f"    标题: {doc['title']}")
        logger.info(f"    内容: {doc['content'][:200]}...")

    logger.info(f"\n✅ 离线中文演示完成！输出目录: {output_dir}")


if __name__ == "__main__":
    # Windows 安全：使用 SelectorEventLoop 避免 ProactorEventLoop 关闭报错
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(main())
