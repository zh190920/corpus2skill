"""
Corpus2Skill 编译流水线。

离线编译阶段：将原始文档语料转换为可导航的技能树。
步骤：加载 → 嵌入 → 聚类 → 摘要 → 标签 → 构建
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional

from .clustering import ClusterNode, HierarchicalClusterer
from .config import CompileConfig
from .embedder import EmbeddingBackend, create_embed_backend
from .loader import Document, load_documents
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

    async def compile(self) -> Path:
        """运行完整编译流水线。

        Returns:
            输出技能目录的路径。
        """
        start = time.time()
        logger.info("=" * 60)
        logger.info("Corpus2Skill 编译开始")
        logger.info("=" * 60)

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

            # 文档级摘要
            self.doc_summaries = await summarizer.summarize_documents(self.documents)

            # 聚类级摘要和标签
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
        skills_dir = builder.build(self.roots, self.documents)

        elapsed = time.time() - start
        logger.info("\n" + "=" * 60)
        logger.info(f"编译完成，耗时 {elapsed:.1f}s")
        logger.info(f"  输出目录: {self.config.output_dir}")
        logger.info(f"  技能数: {len(self.roots)}")
        logger.info(f"  文档数: {len(self.documents)}")
        logger.info("=" * 60)

        return skills_dir


async def compile_corpus(config: CompileConfig) -> Path:
    """编译语料的便捷函数。

    Args:
        config: 编译配置。

    Returns:
        技能目录的路径。
    """
    compiler = Corpus2SkillCompiler(config)
    return await compiler.compile()
