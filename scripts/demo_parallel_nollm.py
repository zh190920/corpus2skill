#!/usr/bin/env python3
"""
Corpus2Skill 并行 SubAgent 无 LLM 演示脚本。

不依赖 LLM 服务器，验证两阶段并行架构：
1. 手册分组加载 + 聚类 + MANUAL_INDEX.json 生成
2. Stage 1 手册关键词匹配
3. SubAgent 创建和工具调用验证
4. 并行 asyncio.gather 执行框架验证

此脚本不调用 LLM，仅验证架构正确性。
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

from corpus2skill.config import CompileConfig, ServeConfig
from corpus2skill.loader import load_documents_grouped, Document
from corpus2skill.embedder import create_embed_backend
from corpus2skill.clustering import HierarchicalClusterer, ClusterNode
from corpus2skill.skill_builder import SkillBuilder
from corpus2skill.navigator import ManualMatcher, ManualSubAgent, NavigatorAgent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


async def main():
    """主流程。"""
    corpus_dir = PROJECT_ROOT / "test_manuals"
    output_dir = PROJECT_ROOT / "test_output_parallel_nollm"

    logger.info("=" * 60)
    logger.info("Corpus2Skill 并行 SubAgent 无 LLM 演示")
    logger.info("=" * 60)

    # ── Step 1: 按手册分组加载 ──
    logger.info("\n[1/7] 按手册分组加载文档...")
    all_docs, manual_groups = load_documents_grouped(corpus_dir, max_chars=8000)
    logger.info(f"  加载 {len(all_docs)} 个文档，分为 {len(manual_groups)} 个手册")
    for name, docs in manual_groups.items():
        logger.info(f"    手册 [{name}]: {len(docs)} 个文档")

    # ── Step 2: 嵌入 ──
    logger.info("\n[2/7] 嵌入文档...")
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
    logger.info("\n[3/7] 按手册分别聚类...")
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
        _assign_mock_labels(roots, docs)
        manual_roots[name] = roots
        logger.info(f"  [{name}]: {n} 个文档 → {len(roots)} 个顶层聚类")

    # ── Step 4: 构建技能树 ──
    logger.info("\n[4/7] 构建技能树...")
    doc_summaries = {d.doc_id: d.title for d in all_docs}
    builder = SkillBuilder(output_dir=output_dir, doc_summaries=doc_summaries)
    skills_dir = builder.build_manual_aware(manual_roots, manual_groups, all_docs)
    logger.info(f"  技能树已构建: {skills_dir}")

    # 生成手册索引
    _write_manual_index(output_dir, manual_groups, doc_summaries, manual_roots)

    # ── Step 5: 测试 Stage 1 手册匹配 ──
    logger.info("\n[5/7] 测试 Stage 1 手册关键词匹配...")
    index_path = output_dir / "MANUAL_INDEX.json"
    with open(index_path, "r", encoding="utf-8") as f:
        manual_index = json.load(f)

    matcher = ManualMatcher(manual_index, threshold=0.15)

    test_queries = [
        "如何配置支付方式？",
        "域名解析到 Wix 怎么操作？",
        "退款流程和支付失败怎么处理？",
        "从域名配置到店铺上线的完整流程是什么？",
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

    # ── Step 6: 验证 SubAgent 创建 ──
    logger.info("\n[6/7] 验证 SubAgent 创建和工具调用...")

    config = ServeConfig(
        skills_dir=skills_dir,
        output_dir=output_dir,
        manual_keyword_match=True,
        max_manuals_to_navigate=3,
        subagent_parallel=True,
    )

    navigator = NavigatorAgent(config)

    # 对每个匹配的手册创建 SubAgent
    test_query = "退款流程和支付失败怎么处理？"
    matched_manuals = matcher.match(test_query)[:3]

    logger.info(f"\n测试查询: {test_query}")
    logger.info(f"匹配手册: {[(n, f'{s:.3f}') for n, s in matched_manuals]}")

    subagents = []
    for manual_name, match_score in matched_manuals:
        subagent = navigator._create_subagent(manual_name, match_score)
        if subagent:
            subagents.append(subagent)
            # 验证工具调用
            skill_md_content = subagent.view_file("SKILL.md")
            has_content = len(skill_md_content) > 0 and not skill_md_content.startswith("错误")
            logger.info(f"  ✅ SubAgent [{manual_name}] 创建成功, "
                       f"文档数: {len(subagent.doc_store)}, "
                       f"SKILL.md 可读: {has_content}")

            # 验证文档检索
            if subagent.doc_store:
                first_doc_id = list(subagent.doc_store.keys())[0]
                doc_content = subagent.get_document(first_doc_id)
                has_doc = not doc_content.startswith("错误")
                logger.info(f"     文档检索测试: doc_id={first_doc_id}, 成功={has_doc}")
        else:
            logger.info(f"  ❌ SubAgent [{manual_name}] 创建失败")

    # ── Step 7: 验证并行执行框架 ──
    logger.info("\n[7/7] 验证并行 asyncio.gather 执行框架...")

    async def _mock_subagent_navigate(sa: ManualSubAgent, delay: float = 0.1) -> dict:
        """模拟 SubAgent 导航（不调用 LLM）。"""
        await asyncio.sleep(delay)  # 模拟异步操作
        # 模拟结果
        first_doc_id = list(sa.doc_store.keys())[0] if sa.doc_store else ""
        return {
            "manual_name": sa.manual_name,
            "answer": f"在《{sa.manual_name}》中找到了相关信息（模拟结果）",
            "turns": 3,
            "strategy": "react",
            "documents_retrieved": [first_doc_id] if first_doc_id else [],
            "match_score": sa.match_score,
            "input_tokens": 100,
            "output_tokens": 50,
            "elapsed": delay,
        }

    start = time.time()
    results = await asyncio.gather(
        *[_mock_subagent_navigate(sa, delay=0.2) for sa in subagents]
    )
    elapsed = time.time() - start

    logger.info(f"\n并行执行结果:")
    logger.info(f"  SubAgent 数: {len(results)}")
    logger.info(f"  并行总耗时: {elapsed:.2f}s (串行需约 {len(results) * 0.2:.2f}s)")
    logger.info(f"  加速比: ~{len(results) * 0.2 / max(elapsed, 0.01):.1f}x")

    for r in results:
        logger.info(f"  [{r['manual_name']}] 匹配分数={r['match_score']:.3f}, "
                   f"检索文档={r['documents_retrieved']}, "
                   f"耗时={r['elapsed']:.2f}s")

    # 验证结果汇总
    if len(results) > 1:
        logger.info(f"\n多手册结果汇总验证:")
        all_docs_retrieved = []
        for r in results:
            all_docs_retrieved.extend(r.get("documents_retrieved", []))
        unique_docs = list(dict.fromkeys(all_docs_retrieved))
        logger.info(f"  合并检索文档: {unique_docs}")
        logger.info(f"  去重前: {len(all_docs_retrieved)}, 去重后: {len(unique_docs)}")

    logger.info("\n" + "=" * 60)
    logger.info("演示完成！")
    logger.info(f"输出目录: {output_dir}")
    logger.info("=" * 60)

    # 清理
    for sa in subagents:
        await sa.close()


def _assign_mock_labels(roots, docs):
    """为聚类节点分配 mock 标签（使用文档标题前缀）。"""
    doc_map = {d.doc_id: d for d in docs}
    for root in roots:
        _assign_mock_label_recursive(root, doc_map)


def _assign_mock_label_recursive(node, doc_map):
    """递归分配 mock 标签。"""
    if not node.label:
        if node.doc_ids:
            doc = doc_map.get(node.doc_ids[0])
            node.label = doc.title[:4] if doc else f"g{node.node_id[-3:]}"
        elif node.children:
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
