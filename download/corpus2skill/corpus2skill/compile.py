"""
Corpus2Skill Compilation Pipeline.

Offline compile phase: transforms a raw document corpus into a navigable skill tree.
Steps: Load → Embed → Cluster → Summarize → Label → Build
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
    """Main compilation pipeline.

    Usage:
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
        """Run the full compilation pipeline.

        Returns:
            Path to the output skills directory.
        """
        start = time.time()
        logger.info("=" * 60)
        logger.info("Corpus2Skill Compilation Starting")
        logger.info("=" * 60)

        # Step 1: Load documents
        logger.info("\n[1/5] Loading documents...")
        self.documents = load_documents(
            self.config.input_dir,
            max_chars=self.config.max_doc_chars,
        )
        if not self.documents:
            raise ValueError(f"No documents found in {self.config.input_dir}")
        logger.info(f"  Loaded {len(self.documents)} documents")

        # Step 2: Embed documents
        logger.info("\n[2/5] Embedding documents...")
        embed_backend = create_embed_backend(
            backend=self.config.embed_backend,
            embed_dim=self.config.embed_dim,
            embed_model=self.config.embed_model,
        )
        texts = [f"{d.title}\n{d.content}" for d in self.documents]
        self.embeddings = await embed_backend.embed(texts)
        logger.info(f"  Embedding shape: {self.embeddings.shape}")

        # Step 3: Hierarchical clustering
        logger.info("\n[3/5] Hierarchical clustering...")
        doc_ids = [d.doc_id for d in self.documents]
        doc_contents = [d.content for d in self.documents]
        clusterer = HierarchicalClusterer(
            branching_ratio=self.config.branching_ratio,
            max_top_clusters=self.config.max_top_clusters,
            min_cluster_size=self.config.min_cluster_size,
            embed_backend=embed_backend,
        )
        self.roots = clusterer.cluster(doc_ids, self.embeddings, doc_contents)
        logger.info(f"  Created {len(self.roots)} top-level skills")

        # Step 4: LLM Summarization and Labeling
        logger.info("\n[4/5] LLM summarization and labeling...")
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

            # Document-level summaries
            self.doc_summaries = await summarizer.summarize_documents(self.documents)

            # Cluster-level summaries and labels
            await summarizer.summarize_clusters(self.roots, self.documents)
        finally:
            await llm_client.close()

        # Step 5: Build skill tree
        logger.info("\n[5/5] Building skill tree...")
        builder = SkillBuilder(
            output_dir=self.config.output_dir,
            doc_summaries=self.doc_summaries,
            compact=self.config.compact,
        )
        skills_dir = builder.build(self.roots, self.documents)

        elapsed = time.time() - start
        logger.info("\n" + "=" * 60)
        logger.info(f"Compilation complete in {elapsed:.1f}s")
        logger.info(f"  Output: {self.config.output_dir}")
        logger.info(f"  Skills: {len(self.roots)}")
        logger.info(f"  Documents: {len(self.documents)}")
        logger.info("=" * 60)

        return skills_dir


async def compile_corpus(config: CompileConfig) -> Path:
    """Convenience function to compile a corpus.

    Args:
        config: Compilation configuration.

    Returns:
        Path to the skills directory.
    """
    compiler = Corpus2SkillCompiler(config)
    return await compiler.compile()
