"""
Async LLM summarizer and labeler for Corpus2Skill.

Uses OpenAI-compatible API (supports Ollama, vLLM, LM Studio, etc.)
for generating cluster summaries and filesystem-safe labels.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Dict, List, Optional, Tuple

import aiohttp

from .clustering import ClusterNode
from .loader import Document

logger = logging.getLogger(__name__)

# --- Prompt Templates ---

DOC_SUMMARY_PROMPT = """Summarize the following document in 2-3 concise sentences.
Focus on: what the document covers, what questions it answers, and key terms or features mentioned.

Document Title: {title}
Document Content:
{content}

Summary:"""

CLUSTER_SUMMARY_PROMPT = """You are analyzing a cluster of related documents. Write a concise summary (3-5 sentences) that describes:
1. The overall topic area of this cluster
2. The types of questions these documents can answer
3. Key terms, features, or concepts covered

Document summaries in this cluster:
{summaries}

Cluster Summary:"""

LABEL_PROMPT = """Generate a short, filesystem-safe label (2-5 words, lowercase, hyphen-separated) for the following cluster of documents.
The label should be descriptive of the topic and suitable as a directory name.
Examples: "wix-payments-ecosystem", "domain-dns-management", "restaurant-orders"

Cluster summary:
{summary}

Label:"""

SYSTEM_PROMPT = "You are a helpful assistant that writes concise, accurate summaries and labels for document clusters."


class AsyncLLMClient:
    """Async OpenAI-compatible LLM client with concurrency control.

    Supports Ollama, vLLM, LM Studio, or any OpenAI-compatible API.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:11434/v1",
        api_key: str = "ollama",
        model: str = "qwen2.5:7b",
        max_concurrent: int = 16,
        temperature: float = 0.3,
        max_tokens: int = 1024,
        timeout: float = 120.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.max_concurrent = max_concurrent
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._session: Optional[aiohttp.ClientSession] = None

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=self.timeout),
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
            )
        return self._session

    async def close(self):
        if self._session and not self._session.closed:
            await self._session.close()

    async def generate(self, prompt: str, system: str = SYSTEM_PROMPT) -> str:
        """Generate a completion for a single prompt with concurrency control."""
        async with self._semaphore:
            return await self._generate_inner(prompt, system)

    async def _generate_inner(self, prompt: str, system: str) -> str:
        """Internal generation with retry logic."""
        session = await self._get_session()
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

        for attempt in range(3):
            try:
                async with session.post(
                    f"{self.base_url}/chat/completions",
                    json=payload,
                ) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        content = data["choices"][0]["message"]["content"]
                        return content.strip()
                    elif resp.status == 429:
                        wait = min(2 ** attempt * 2, 30)
                        logger.warning(f"Rate limited, waiting {wait}s...")
                        await asyncio.sleep(wait)
                    else:
                        text = await resp.text()
                        logger.error(f"LLM API error {resp.status}: {text[:200]}")
                        raise RuntimeError(f"LLM API error {resp.status}")
            except aiohttp.ClientError as e:
                logger.warning(f"LLM request failed (attempt {attempt+1}): {e}")
                if attempt < 2:
                    await asyncio.sleep(2 ** attempt)

        raise RuntimeError(f"LLM generation failed after 3 attempts")

    async def batch_generate(
        self, prompts: List[Tuple[str, str]], system: str = SYSTEM_PROMPT
    ) -> List[str]:
        """Generate completions for multiple prompts concurrently.

        Args:
            prompts: List of (prompt_text, prompt_id) tuples.
            system: System prompt.

        Returns:
            List of generated strings, same order as input.
        """
        tasks = [self.generate(prompt, system) for prompt, _ in prompts]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        outputs = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.error(f"Failed to generate for prompt {i}: {result}")
                outputs.append("")
            else:
                outputs.append(result)

        return outputs


class ClusterSummarizer:
    """Generates summaries and labels for cluster nodes using an LLM.

    Implements the two-phase summarization from the paper:
    1. Document-level summaries (one per document)
    2. Cluster-level summaries (one per cluster node, bottom-up)
    3. Labels (filesystem-safe, 2-5 words)
    """

    def __init__(self, llm_client: AsyncLLMClient):
        self.llm = llm_client
        self._doc_summaries: Dict[str, str] = {}

    async def summarize_documents(
        self, documents: List[Document], batch_size: int = 32
    ) -> Dict[str, str]:
        """Generate summaries for all documents.

        Args:
            documents: List of Document objects.
            batch_size: Number of concurrent LLM calls per batch.

        Returns:
            Dict mapping doc_id -> summary text.
        """
        logger.info(f"Summarizing {len(documents)} documents...")

        # Prepare prompts
        prompts = []
        for doc in documents:
            prompt = DOC_SUMMARY_PROMPT.format(
                title=doc.title,
                content=doc.content[:3000],  # Truncate for prompt efficiency
            )
            prompts.append((prompt, doc.doc_id))

        # Process in batches
        all_results = []
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i : i + batch_size]
            results = await self.llm.batch_generate(batch)
            all_results.extend(results)
            logger.info(f"Summarized documents {i+1}-{min(i+batch_size, len(prompts))}/{len(prompts)}")

        # Map doc_id -> summary
        for i, doc in enumerate(documents):
            self._doc_summaries[doc.doc_id] = all_results[i] if i < len(all_results) else doc.title

        logger.info(f"Document summarization complete: {len(self._doc_summaries)} summaries")
        return self._doc_summaries

    async def summarize_clusters(
        self, nodes: List[ClusterNode], documents: List[Document]
    ) -> None:
        """Generate summaries and labels for all cluster nodes, bottom-up.

        This traverses the hierarchy from leaves to roots, generating
        summaries at each level based on child summaries.
        """
        # Build doc_id -> content mapping
        doc_map = {d.doc_id: d for d in documents}

        # Collect all nodes in bottom-up order
        all_nodes = self._collect_nodes_bottom_up(nodes)

        logger.info(f"Summarizing {len(all_nodes)} cluster nodes...")

        # Process level by level (bottom-up)
        current_level = 1
        while True:
            level_nodes = [n for n in all_nodes if n.level == current_level]
            if not level_nodes:
                break

            logger.info(f"Summarizing {len(level_nodes)} nodes at level {current_level}")

            # Prepare cluster summary prompts
            prompts = []
            for node in level_nodes:
                child_summaries = self._get_child_summaries(node, doc_map)
                prompt = CLUSTER_SUMMARY_PROMPT.format(summaries=child_summaries)
                prompts.append((prompt, node.node_id))

            # Generate summaries
            if prompts:
                results = await self.llm.batch_generate(prompts)
                for i, node in enumerate(level_nodes):
                    node.summary = results[i] if i < len(results) else ""

            # Generate labels
            label_prompts = []
            for node in level_nodes:
                prompt = LABEL_PROMPT.format(summary=node.summary[:500])
                label_prompts.append((prompt, node.node_id))

            if label_prompts:
                labels = await self.llm.batch_generate(label_prompts)
                for i, node in enumerate(level_nodes):
                    raw_label = labels[i] if i < len(labels) else f"group-{node.node_id}"
                    node.label = self._sanitize_label(raw_label)

            current_level += 1

        logger.info("Cluster summarization complete")

    def _get_child_summaries(
        self, node: ClusterNode, doc_map: Dict[str, Document]
    ) -> str:
        """Collect summaries of children for a cluster node."""
        summaries = []

        if node.children:
            for child in node.children:
                if child.summary:
                    summaries.append(f"- {child.label}: {child.summary}")
                elif child.doc_ids:
                    # Leaf node without summary yet - use doc titles
                    titles = []
                    for did in child.doc_ids[:5]:
                        doc = doc_map.get(did)
                        if doc:
                            titles.append(doc.title)
                    summaries.append(f"- {child.label or child.node_id}: {', '.join(titles)}")
        elif node.doc_ids:
            # Leaf cluster - use document summaries
            for did in node.doc_ids[:10]:
                if did in self._doc_summaries:
                    summaries.append(f"- {self._doc_summaries[did]}")
                else:
                    doc = doc_map.get(did)
                    if doc:
                        summaries.append(f"- {doc.title}")

        if not summaries:
            return "No documents available."

        return "\n".join(summaries)

    def _collect_nodes_bottom_up(self, roots: List[ClusterNode]) -> List[ClusterNode]:
        """Collect all nodes in bottom-up order (leaves first, roots last)."""
        visited = set()
        result = []

        def _visit(node: ClusterNode):
            if node.node_id in visited:
                return
            visited.add(node.node_id)
            for child in node.children:
                _visit(child)
            result.append(node)

        for root in roots:
            _visit(root)

        return result

    @staticmethod
    def _sanitize_label(raw: str) -> str:
        """Sanitize a raw label into a filesystem-safe, hyphen-separated form."""
        # Remove quotes, punctuation, and extra whitespace
        label = raw.strip().strip('"\'`')
        # Convert to lowercase
        label = label.lower()
        # Replace spaces and underscores with hyphens
        label = re.sub(r"[\s_]+", "-", label)
        # Remove non-alphanumeric characters (except hyphens)
        label = re.sub(r"[^a-z0-9\-]", "", label)
        # Collapse multiple hyphens
        label = re.sub(r"-{2,}", "-", label)
        # Trim leading/trailing hyphens
        label = label.strip("-")
        # Limit length
        label = label[:50]

        return label or "unnamed"
