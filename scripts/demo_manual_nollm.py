#!/usr/bin/env python3
"""
Corpus2Skill 手册模式无 LLM 演示脚本。

不依赖 LLM 服务器，使用 mock 摘要验证：
1. 手册分组加载
2. 手册内聚类
3. MANUAL_INDEX.json 生成
4. 手册关键词匹配 (Stage 1)
5. 技能树构建
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from corpus2skill.config import CompileConfig
from corpus2skill.loader import load_documents_grouped, Document
from corpus2skill.embedder import create_embed_backend
from corpus2skill.clustering import HierarchicalClusterer, ClusterNode
from corpus2skill.skill_builder import SkillBuilder
from corpus2skill.navigator import ManualMatcher

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


async def main():
    """主流程。"""
    corpus_dir = PROJECT_ROOT / "test_manuals"
    output_dir = PROJECT_ROOT / "test_output_manuals_nollm"

    logger.info("=" * 60)
    logger.info("Corpus2Skill 手册模式无 LLM 演示")
    logger.info("=" * 60)

    # ── Step 1: 按手册分组加载 ──
    logger.info("\n[1/5] 按手册分组加载文档...")
    all_docs, manual_groups = load_documents_grouped(corpus_dir, max_chars=8000)
    logger.info(f"  加载 {len(all_docs)} 个文档，分为 {len(manual_groups)} 个手册")

    # ── Step 2: 嵌入 ──
    logger.info("\n[2/5] 嵌入文档...")
    embed_backend = create_embed_backend(backend="tfidf", embed_dim=64, language="chinese")
    texts = [f"{d.title}\n{d.content}" for d in all_docs]
    all_embeddings = await embed_backend.embed(texts)
    logger.info(f"  嵌入形状: {all_embeddings.shape}")

    # 按手册分片
    doc_id_to_idx = {d.doc_id: i for i, d in enumerate(all_docs)}
    manual_embeddings = {}
    for name, docs in manual_groups.items():
        indices = [doc_id_to_idx[d.doc_id] for d in docs if d.doc_id in doc_id_to_idx]
        if indices:
            manual_embeddings[name] = all_embeddings[indices]

    # ── Step 3: 手册内聚类 ──
    logger.info("\n[3/5] 按手册分别聚类...")
    manual_roots = {}
    for name, docs in manual_groups.items():
        if len(docs) < 2:
            node = ClusterNode(
                node_id=f"M-{name[:8]}",
                label=name,
                level=1,
                doc_ids=[d.doc_id for d in docs],
            )
            manual_roots[name] = [node]
            logger.info(f"  [{name}]: 单文档，跳过聚类")
            continue

        n = len(docs)
        br = min(10, max(3, n // 3))
        clusterer = HierarchicalClusterer(branching_ratio=br, max_top_clusters=4, min_cluster_size=2)
        roots = clusterer.cluster([d.doc_id for d in docs], manual_embeddings[name], [d.content for d in docs])

        # 使用文档标题作为 mock 标签
        _assign_mock_labels(roots, docs)

        manual_roots[name] = roots
        logger.info(f"  [{name}]: {n} 个文档 → {len(roots)} 个顶层聚类")

    # ── Step 4: 构建技能树 ──
    logger.info("\n[4/5] 构建技能树...")
    doc_summaries = {d.doc_id: d.title for d in all_docs}

    builder = SkillBuilder(output_dir=output_dir, doc_summaries=doc_summaries)
    skills_dir = builder.build_manual_aware(manual_roots, manual_groups, all_docs)
    logger.info(f"  技能树已构建: {skills_dir}")

    # 生成手册索引
    _write_manual_index(output_dir, manual_groups, doc_summaries, manual_roots)

    # ── Step 5: 测试手册匹配 ──
    logger.info("\n[5/5] 测试 Stage 1 手册关键词匹配...")

    index_path = output_dir / "MANUAL_INDEX.json"
    with open(index_path, "r", encoding="utf-8") as f:
        manual_index = json.load(f)

    matcher = ManualMatcher(manual_index, threshold=0.15)

    test_queries = [
        "如何配置支付方式？",
        "退款流程是怎样的？",
        "域名解析到 Wix 怎么操作？",
        "怎么修改店铺布局？",
        "DNS 设置方法",
        "支付被拒怎么办？",
    ]

    logger.info("\n" + "=" * 60)
    logger.info("Stage 1 手册匹配结果")
    logger.info("=" * 60)

    for query in test_queries:
        matched = matcher.match(query)
        logger.info(f"\n❓ 查询: {query}")
        if matched:
            for name, score in matched:
                logger.info(f"  ✅ 匹配: [{name}] 分数={score:.3f}")
        else:
            logger.info(f"  ⚠️ 未匹配到手册（将搜索全部）")

    logger.info("\n" + "=" * 60)
    logger.info("演示完成！")
    logger.info(f"输出目录: {output_dir}")
    logger.info("=" * 60)


def _assign_mock_labels(roots, docs):
    """为聚类节点分配 mock 标签（使用文档标题前缀）。"""
    doc_map = {d.doc_id: d for d in docs}
    for root in roots:
        _assign_mock_label_recursive(root, doc_map)


def _assign_mock_label_recursive(node, doc_map):
    """递归分配 mock 标签。"""
    if not node.label:
        if node.doc_ids:
            # 用第一个文档标题的前4个字作为标签
            doc = doc_map.get(node.doc_ids[0])
            node.label = doc.title[:4] if doc else f"g{node.node_id[-3:]}"
        elif node.children:
            # 用子标签组合
            child_labels = [c.label or f"g{i}" for i, c in enumerate(node.children[:3])]
            node.label = "-".join(child_labels)

    node.summary = f"关于 {node.label} 的文档分组" if not node.summary else node.summary

    for child in node.children:
        _assign_mock_label_recursive(child, doc_map)


def _write_manual_index(output_dir, manual_groups, doc_summaries, manual_roots):
    """生成 MANUAL_INDEX.json。"""
    import re
    from collections import Counter

    def tokenize(text):
        words = set()
        for w in re.findall(r'[a-zA-Z]{2,}', text):
            words.add(w.lower())
        for seg in re.findall(r'[\u4e00-\u9fff]+', text):
            for ch in seg:
                words.add(ch)
            for i in range(len(seg) - 1):
                words.add(seg[i:i+2])
        return list(words)

    index = {}
    for name, docs in manual_groups.items():
        keywords = set(tokenize(name))
        title_words = []
        for doc in docs[:20]:
            title_words.extend(tokenize(doc.title))
        for word, count in Counter(title_words).most_common(15):
            if count >= 1 and len(word) >= 2:
                keywords.add(word)

        # 找到对应的技能目录
        skills_dir = output_dir / "skills"
        skill_dir_name = ""
        if skills_dir.exists():
            for d in skills_dir.iterdir():
                if d.is_dir():
                    # 检查 SKILL.md 中的 manual_name
                    skill_md = d / "SKILL.md"
                    if skill_md.exists():
                        content = skill_md.read_text(encoding="utf-8")
                        if name in content:
                            skill_dir_name = d.name
                            break

        index[name] = {
            "manual_name": name,
            "keywords": sorted(keywords),
            "num_documents": len(docs),
            "doc_ids": [d.doc_id for d in docs],
            "skill_dir": skill_dir_name or f"manual-{name}",
            "summary": doc_summaries.get(docs[0].doc_id, "")[:200] if docs else "",
            "titles_sample": [d.title for d in docs[:10]],
        }

    output_path = output_dir / "MANUAL_INDEX.json"
    output_path.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(f"手册索引已写入: {output_path}")


if __name__ == "__main__":
    asyncio.run(main())
