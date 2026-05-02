#!/usr/bin/env python3
"""
Offline demo/test script for Corpus2Skill.

This script tests the compilation pipeline WITHOUT requiring an LLM server.
It uses mock summaries instead of actual LLM generation, allowing you to
verify the clustering and skill tree building work correctly.

Usage:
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
    """Generate mock summaries for cluster nodes (no LLM needed)."""
    doc_map = {d.doc_id: d for d in documents}

    def _summarize_node(node, level=0):
        if node.doc_ids:
            titles = [doc_map[did].title for did in node.doc_ids if did in doc_map]
            node.summary = f"Documents about: {', '.join(titles[:5])}"
            node.label = _make_label(titles[0] if titles else "group")
        elif node.children:
            for child in node.children:
                _summarize_node(child, level + 1)
            child_labels = [c.label or "unnamed" for c in node.children]
            node.summary = f"Collection of topics: {', '.join(child_labels[:5])}"
            node.label = _make_label(child_labels[0] if child_labels else "group")

    for node in nodes:
        _summarize_node(node)


def _make_label(title: str) -> str:
    """Create a simple filesystem-safe label from a title."""
    import re
    label = title.lower()
    label = re.sub(r"[^a-z0-9\s-]", "", label)
    label = re.sub(r"[\s]+", "-", label)
    label = label.strip("-")[:40]
    return label or "unnamed"


async def main():
    """Run offline demo without LLM."""
    logger.info("🧭 Corpus2Skill Offline Demo (No LLM Required)")
    logger.info("")

    corpus_dir = PROJECT_ROOT / "test_corpus"
    output_dir = PROJECT_ROOT / "test_output_no_llm"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Load documents
    logger.info("\n[1/4] Loading documents...")
    documents = load_documents(corpus_dir)
    logger.info(f"  Loaded {len(documents)} documents:")
    for doc in documents:
        logger.info(f"    - {doc.doc_id}: {doc.title} ({len(doc.content)} chars)")

    # Step 2: Embed
    logger.info("\n[2/4] Embedding documents...")
    embed_backend = create_embed_backend("tfidf", embed_dim=64)
    texts = [f"{d.title}\n{d.content}" for d in documents]
    embeddings = await embed_backend.embed(texts)
    logger.info(f"  Embedding shape: {embeddings.shape}")

    # Step 3: Cluster
    logger.info("\n[3/4] Hierarchical clustering...")
    doc_ids = [d.doc_id for d in documents]
    doc_contents = [d.content for d in documents]
    clusterer = HierarchicalClusterer(
        branching_ratio=3,
        max_top_clusters=4,
        min_cluster_size=2,
    )
    roots = clusterer.cluster(doc_ids, embeddings, doc_contents)
    logger.info(f"  Created {len(roots)} top-level skills")

    # Mock summaries
    mock_summarize(roots, documents)

    # Step 4: Build skill tree
    logger.info("\n[4/4] Building skill tree...")
    doc_summaries = {d.doc_id: d.title for d in documents}
    builder = SkillBuilder(
        output_dir=output_dir,
        doc_summaries=doc_summaries,
    )
    skills_dir = builder.build(roots, documents)

    # Inspect the tree
    logger.info("\n" + "=" * 60)
    logger.info("SKILL TREE STRUCTURE")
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

    # Test document retrieval
    logger.info("\n" + "=" * 60)
    logger.info("DOCUMENT RETRIEVAL TEST")
    logger.info("=" * 60)

    docs_path = output_dir / "documents.json"
    if docs_path.exists():
        with open(docs_path, "r") as f:
            doc_store = json.load(f)
        logger.info(f"  Document store: {len(doc_store)} documents")

        # Retrieve a sample document
        sample_id = list(doc_store.keys())[0]
        doc = doc_store[sample_id]
        logger.info(f"\n  Sample document ({sample_id}):")
        logger.info(f"    Title: {doc['title']}")
        logger.info(f"    Content: {doc['content'][:200]}...")

    logger.info(f"\n✅ Offline demo complete! Output: {output_dir}")


if __name__ == "__main__":
    asyncio.run(main())
