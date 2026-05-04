"""
Corpus2Skill 编译流水线。

离线编译阶段：将原始文档语料转换为可导航的技能树。
支持两种模式：
1. 传统模式（group_by_manual=False）：所有文档混合聚类
2. 手册模式（group_by_manual=True）：按手册名分组，手册内分别聚类

步骤：加载 → 分组(可选) → 嵌入 → 聚类 → 摘要 → 标签 → 构建 → 生成手册索引
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .clustering import ClusterNode, HierarchicalClusterer
from .config import CompileConfig
from .embedder import EmbeddingBackend, create_embed_backend
from .loader import Document, load_documents, load_documents_grouped
from .skill_builder import SkillBuilder
from .summarizer import AsyncLLMClient, ClusterSummarizer

logger = logging.getLogger(__name__)


class Corpus2SkillCompiler:
    """主编译流水线。

    用法:
        config = CompileConfig(input_dir="./corpus", output_dir="./output")
        compiler = Corpus2SkillCompiler(config)
        await compiler.compile()
    """

    def __init__(self, config: CompileConfig):
        self.config = config
        self.documents: List[Document] = []
        self.embeddings: Optional[object] = None
        self.roots: List[ClusterNode] = []
        self.doc_summaries: Dict[str, str] = {}
        self.manual_groups: Dict[str, List[Document]] = {}
        # 手册级聚类结果: {manual_name: [ClusterNode]}
        self.manual_roots: Dict[str, List[ClusterNode]] = {}
        # 手册级嵌入: {manual_name: np.ndarray}
        self.manual_embeddings: Dict[str, object] = {}

    async def compile(self) -> Path:
        """运行完整编译流水线。

        Returns:
            输出技能目录的路径。
        """
        start = time.time()
        logger.info("=" * 60)
        logger.info("Corpus2Skill 编译开始")
        logger.info(f"  模式: {'手册分组' if self.config.group_by_manual else '混合聚类'}")
        logger.info("=" * 60)

        if self.config.group_by_manual:
            await self._compile_manual_mode()
        else:
            await self._compile_flat_mode()

        elapsed = time.time() - start
        logger.info("\n" + "=" * 60)
        logger.info(f"编译完成，耗时 {elapsed:.1f}s")
        logger.info(f"  输出目录: {self.config.output_dir}")
        logger.info(f"  文档数: {len(self.documents)}")
        if self.manual_groups:
            logger.info(f"  手册数: {len(self.manual_groups)}")
        logger.info("=" * 60)

        return self.config.output_dir / "skills"

    # ── 手册模式编译 ──

    async def _compile_manual_mode(self):
        """手册分组模式：每个手册独立聚类，构建手册索引。"""

        # 步骤1：按手册分组加载
        logger.info("\n[1/6] 按手册分组加载文档...")
        self.documents, self.manual_groups = load_documents_grouped(
            self.config.input_dir,
            max_chars=self.config.max_doc_chars,
        )
        if not self.documents:
            raise ValueError(f"在 {self.config.input_dir} 中未找到文档")
        logger.info(f"  已加载 {len(self.documents)} 个文档，分为 {len(self.manual_groups)} 个手册")

        # 步骤2：嵌入（全局 TF-IDF，但可按手册分片）
        logger.info("\n[2/6] 嵌入文档...")
        embed_backend = create_embed_backend(
            backend=self.config.embed_backend,
            embed_dim=self.config.embed_dim,
            embed_model=self.config.embed_model,
            language=self.config.language,
        )
        texts = [f"{d.title}\n{d.content}" for d in self.documents]
        all_embeddings = await embed_backend.embed(texts)
        logger.info(f"  全局嵌入形状: {all_embeddings.shape}")

        # 按手册分片嵌入
        doc_id_to_idx = {d.doc_id: i for i, d in enumerate(self.documents)}
        for manual_name, docs in self.manual_groups.items():
            indices = [doc_id_to_idx[d.doc_id] for d in docs if d.doc_id in doc_id_to_idx]
            if indices:
                self.manual_embeddings[manual_name] = all_embeddings[indices]
                logger.info(f"  手册 [{manual_name}] 嵌入: {len(indices)} 个文档")

        # 步骤3-4：每个手册独立聚类
        logger.info("\n[3/6] 按手册分别进行层次聚类...")
        for manual_name, docs in self.manual_groups.items():
            if len(docs) < 2:
                # 单文档手册：创建单节点
                node = ClusterNode(
                    node_id=f"M-{manual_name[:8]}",
                    label=_sanitize_for_label(manual_name),
                    level=1,
                    doc_ids=[d.doc_id for d in docs],
                    embedding=self.manual_embeddings.get(manual_name, all_embeddings[0:1]).mean(axis=0),
                )
                self.manual_roots[manual_name] = [node]
                logger.info(f"  手册 [{manual_name}]: 单文档，跳过聚类")
                continue

            doc_ids = [d.doc_id for d in docs]
            doc_contents = [d.content for d in docs]
            embeddings = self.manual_embeddings[manual_name]

            # 手册内聚类参数：小手册用较小的分支比
            n_docs = len(docs)
            br = min(self.config.branching_ratio, max(3, n_docs // 3))
            k = min(self.config.max_top_clusters, max(1, n_docs // br))

            clusterer = HierarchicalClusterer(
                branching_ratio=br,
                max_top_clusters=k,
                min_cluster_size=max(2, n_docs // 20),
                embed_backend=embed_backend,
            )
            roots = clusterer.cluster(doc_ids, embeddings, doc_contents)
            self.manual_roots[manual_name] = roots
            logger.info(f"  手册 [{manual_name}]: {n_docs} 个文档 → {len(roots)} 个顶层聚类")

        # 步骤4：LLM 摘要和标签
        logger.info("\n[4/6] LLM 摘要和标签生成...")
        llm_client = AsyncLLMClient(
            base_url=self.config.llm_base_url,
            api_key=self.config.llm_api_key,
            model=self.config.llm_model,
            max_concurrent=self.config.llm_max_concurrent,
            temperature=self.config.llm_temperature,
            max_tokens=self.config.llm_max_tokens,
        )
        try:
            summarizer = ClusterSummarizer(llm_client)

            # 文档级摘要（全部文档）
            self.doc_summaries = await summarizer.summarize_documents(self.documents)

            # 每个手册内聚类级摘要
            for manual_name, roots in self.manual_roots.items():
                manual_docs = self.manual_groups[manual_name]
                await summarizer.summarize_clusters(roots, manual_docs)
                logger.info(f"  手册 [{manual_name}] 摘要生成完成")
        finally:
            await llm_client.close()

        # 步骤5：构建技能树
        logger.info("\n[5/6] 构建技能树...")
        builder = SkillBuilder(
            output_dir=self.config.output_dir,
            doc_summaries=self.doc_summaries,
            compact=self.config.compact,
        )
        skills_dir = builder.build_manual_aware(
            self.manual_roots, self.manual_groups, self.documents
        )

        # 步骤6：生成手册索引
        logger.info("\n[6/6] 生成手册索引 (MANUAL_INDEX.json)...")
        self._write_manual_index()

    # ── 传统模式编译（保持向后兼容）──

    async def _compile_flat_mode(self):
        """传统混合聚类模式。"""
        # 步骤1：加载文档
        logger.info("\n[1/5] 加载文档...")
        self.documents = load_documents(
            self.config.input_dir,
            max_chars=self.config.max_doc_chars,
        )
        if not self.documents:
            raise ValueError(f"在 {self.config.input_dir} 中未找到文档")
        logger.info(f"  已加载 {len(self.documents)} 个文档")

        # 步骤2：嵌入文档
        logger.info("\n[2/5] 嵌入文档...")
        embed_backend = create_embed_backend(
            backend=self.config.embed_backend,
            embed_dim=self.config.embed_dim,
            embed_model=self.config.embed_model,
            language=self.config.language,
        )
        texts = [f"{d.title}\n{d.content}" for d in self.documents]
        self.embeddings = await embed_backend.embed(texts)
        logger.info(f"  嵌入形状: {self.embeddings.shape}")

        # 步骤3：层次聚类
        logger.info("\n[3/5] 层次聚类...")
        doc_ids = [d.doc_id for d in self.documents]
        doc_contents = [d.content for d in self.documents]
        clusterer = HierarchicalClusterer(
            branching_ratio=self.config.branching_ratio,
            max_top_clusters=self.config.max_top_clusters,
            min_cluster_size=self.config.min_cluster_size,
            embed_backend=embed_backend,
        )
        self.roots = clusterer.cluster(doc_ids, self.embeddings, doc_contents)
        logger.info(f"  创建了 {len(self.roots)} 个顶层技能")

        # 步骤4：LLM 摘要和标签
        logger.info("\n[4/5] LLM 摘要和标签生成...")
        llm_client = AsyncLLMClient(
            base_url=self.config.llm_base_url,
            api_key=self.config.llm_api_key,
            model=self.config.llm_model,
            max_concurrent=self.config.llm_max_concurrent,
            temperature=self.config.llm_temperature,
            max_tokens=self.config.llm_max_tokens,
        )
        try:
            summarizer = ClusterSummarizer(llm_client)
            self.doc_summaries = await summarizer.summarize_documents(self.documents)
            await summarizer.summarize_clusters(self.roots, self.documents)
        finally:
            await llm_client.close()

        # 步骤5：构建技能树
        logger.info("\n[5/5] 构建技能树...")
        builder = SkillBuilder(
            output_dir=self.config.output_dir,
            doc_summaries=self.doc_summaries,
            compact=self.config.compact,
        )
        builder.build(self.roots, self.documents)

    # ── 手册索引生成 ──

    def _write_manual_index(self):
        """生成 MANUAL_INDEX.json，包含手册名、关键词、路径等信息。

        这是两阶段导航的核心索引文件：
        - Stage 1: 查询时按手册名关键词匹配此索引
        - Stage 2: 在匹配的手册技能树内导航
        """
        index = {}
        for manual_name, docs in self.manual_groups.items():
            # 收集手册关键词：从手册名提取 + 从文档标题提取
            keywords = set()

            # 从手册名分词（中文按字/词切分，英文按空格）
            name_words = _tokenize_chinese(manual_name)
            keywords.update(name_words)

            # 从文档标题中提取高频词
            title_words = []
            for doc in docs[:20]:  # 取前20个文档标题
                title_words.extend(_tokenize_chinese(doc.title))
            # 取出现 >= 2 次的标题词
            from collections import Counter
            title_counter = Counter(title_words)
            for word, count in title_counter.most_common(15):
                if count >= 1 and len(word) >= 2:
                    keywords.add(word)

            # 手册路径
            manual_label = _sanitize_for_label(manual_name)
            skill_dir_name = None
            skills_dir = self.config.output_dir / "skills"
            if skills_dir.exists():
                for d in skills_dir.iterdir():
                    if d.is_dir() and manual_label in d.name:
                        skill_dir_name = d.name
                        break

            index[manual_name] = {
                "manual_name": manual_name,
                "keywords": sorted(keywords),
                "num_documents": len(docs),
                "doc_ids": [d.doc_id for d in docs],
                "skill_dir": skill_dir_name or f"manual-{manual_label}",
                "summary": self.doc_summaries.get(docs[0].doc_id, "")[:200] if docs else "",
                "titles_sample": [d.title for d in docs[:10]],
            }

        output_path = self.config.output_dir / "MANUAL_INDEX.json"
        output_path.write_text(
            json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        logger.info(f"手册索引已写入: {output_path} ({len(index)} 个手册)")


def _sanitize_for_label(text: str) -> str:
    """将中文文本转为文件系统安全标签（拼音或简化）。"""
    # 简化处理：去特殊字符、空格替换为连字符
    label = text.strip()
    label = re.sub(r'[\\/:*?"<>|]', '', label)
    label = re.sub(r'\s+', '-', label)
    label = re.sub(r'[^a-zA-Z0-9\u4e00-\u9fff\-]', '', label)
    return label[:50] or "unnamed"


def _tokenize_chinese(text: str) -> List[str]:
    """简单的中文分词：按字和常见双字组合切分。

    对于没有分词器的环境，使用 n-gram 方式提取关键词。
    """
    words = set()
    # 英文单词
    eng_words = re.findall(r'[a-zA-Z]{2,}', text)
    words.update(w.lower() for w in eng_words)

    # 中文字符（单字和双字组合）
    cn_chars = re.findall(r'[\u4e00-\u9fff]+', text)
    for segment in cn_chars:
        # 单字
        for ch in segment:
            words.add(ch)
        # 双字组合
        for i in range(len(segment) - 1):
            words.add(segment[i:i+2])
        # 三字组合
        for i in range(len(segment) - 2):
            words.add(segment[i:i+3])

    return list(words)


async def compile_corpus(config: CompileConfig) -> Path:
    """编译语料的便捷函数。

    Args:
        config: 编译配置。

    Returns:
        技能目录的路径。
    """
    compiler = Corpus2SkillCompiler(config)
    result = await compiler.compile()
    return result
