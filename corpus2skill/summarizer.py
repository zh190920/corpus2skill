"""
Corpus2Skill 异步 LLM 摘要生成器。

使用 OpenAI 兼容 API（支持 Ollama、vLLM、LM Studio 等）
生成聚类摘要和文件系统安全的标签。
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import sys
from typing import Dict, List, Optional, Tuple

import aiohttp

from .clustering import ClusterNode
from .loader import Document

logger = logging.getLogger(__name__)

# --- 提示词模板 ---

DOC_SUMMARY_PROMPT = """请用2-3句简洁的中文概括以下文档内容。
重点关注：文档涵盖什么内容、能回答哪些问题、提到了哪些关键术语或功能。

文档标题: {title}
文档内容:
{content}

摘要:"""

CLUSTER_SUMMARY_PROMPT = """你正在分析一组相关文档。请用3-5句中文写一段简洁的摘要，描述：
1. 这组文档的整体主题领域
2. 这些文档能回答什么类型的问题
3. 涵盖的关键术语、功能或概念

该聚类中的文档摘要:
{summaries}

聚类摘要:"""

LABEL_PROMPT = """为以下文档聚类生成一个简短的、文件系统安全的标签（2-5个词，小写，用连字符分隔）。
标签应该描述主题并适合作为目录名。
示例: "wix-payments-ecosystem", "domain-dns-management", "restaurant-orders"
对于中文主题，请使用拼音或英文翻译作为标签。
示例: "zhifu-peizhi"(支付配置), "yuming-guanli"(域名管理), "dianpu-jiemian"(店铺界面)

聚类摘要:
{summary}

标签:"""

SYSTEM_PROMPT = "你是一个有帮助的助手，擅长为文档聚类撰写简洁、准确的中文摘要和标签。"


class AsyncLLMClient:
    """异步 OpenAI 兼容 LLM 客户端，支持并发控制。

    支持 Ollama、vLLM、LM Studio 或任何 OpenAI 兼容 API。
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
            # connector_owner=False + 手动关闭 connector 解决 Windows 事件循环关闭问题
            self._connector = aiohttp.TCPConnector(limit=64, force_close=True)
            self._session = aiohttp.ClientSession(
                connector=self._connector,
                timeout=aiohttp.ClientTimeout(total=self.timeout),
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
            )
        return self._session

    async def close(self):
        """安全关闭 session 和 connector，防止 Windows 事件循环报错。"""
        if self._session and not self._session.closed:
            await self._session.close()
        if hasattr(self, '_connector') and self._connector and not self._connector.closed:
            await self._connector.close()

    async def generate(self, prompt: str, system: str = SYSTEM_PROMPT) -> str:
        """带并发控制的单次生成。"""
        async with self._semaphore:
            return await self._generate_inner(prompt, system)

    async def _generate_inner(self, prompt: str, system: str) -> str:
        """带重试逻辑的内部生成。"""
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
                        logger.warning(f"请求被限流，等待 {wait}s...")
                        await asyncio.sleep(wait)
                    else:
                        text = await resp.text()
                        logger.error(f"LLM API 错误 {resp.status}: {text[:200]}")
                        raise RuntimeError(f"LLM API 错误 {resp.status}")
            except aiohttp.ClientError as e:
                logger.warning(f"LLM 请求失败（第 {attempt+1} 次尝试）: {e}")
                if attempt < 2:
                    await asyncio.sleep(2 ** attempt)

        raise RuntimeError(f"LLM 生成在 3 次尝试后失败")

    async def batch_generate(
        self, prompts: List[Tuple[str, str]], system: str = SYSTEM_PROMPT
    ) -> List[str]:
        """并发生成多个提示的完成结果。

        Args:
            prompts: (提示文本, 提示ID) 元组列表。
            system: 系统提示词。

        Returns:
            生成的字符串列表，与输入顺序相同。
        """
        tasks = [self.generate(prompt, system) for prompt, _ in prompts]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        outputs = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.error(f"第 {i} 个提示生成失败: {result}")
                outputs.append("")
            else:
                outputs.append(result)

        return outputs


class ClusterSummarizer:
    """使用 LLM 为聚类节点生成摘要和标签。

    实现论文中的两阶段摘要：
    1. 文档级摘要（每个文档一个）
    2. 聚类级摘要（每个聚类节点一个，自底向上）
    3. 标签（文件系统安全，2-5个词）
    """

    def __init__(self, llm_client: AsyncLLMClient):
        self.llm = llm_client
        self._doc_summaries: Dict[str, str] = {}

    async def summarize_documents(
        self, documents: List[Document], batch_size: int = 32
    ) -> Dict[str, str]:
        """为所有文档生成摘要。

        Args:
            documents: Document 对象列表。
            batch_size: 每批并发 LLM 调用数。

        Returns:
            doc_id -> 摘要文本 的映射字典。
        """
        logger.info(f"正在为 {len(documents)} 个文档生成摘要...")

        # 准备提示词
        prompts = []
        for doc in documents:
            prompt = DOC_SUMMARY_PROMPT.format(
                title=doc.title,
                content=doc.content[:3000],  # 截断以提高效率
            )
            prompts.append((prompt, doc.doc_id))

        # 分批处理
        all_results = []
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i : i + batch_size]
            results = await self.llm.batch_generate(batch)
            all_results.extend(results)
            logger.info(f"已完成 {i+1}-{min(i+batch_size, len(prompts))}/{len(prompts)} 个文档的摘要")

        # 映射 doc_id -> 摘要
        for i, doc in enumerate(documents):
            self._doc_summaries[doc.doc_id] = all_results[i] if i < len(all_results) else doc.title

        logger.info(f"文档摘要生成完成: {len(self._doc_summaries)} 个摘要")
        return self._doc_summaries

    async def summarize_clusters(
        self, nodes: List[ClusterNode], documents: List[Document]
    ) -> None:
        """为所有聚类节点生成摘要和标签，自底向上。

        从叶子到根遍历层次结构，基于子节点摘要生成每个层级的摘要。
        """
        # 构建 doc_id -> content 映射
        doc_map = {d.doc_id: d for d in documents}

        # 按自底向上顺序收集所有节点
        all_nodes = self._collect_nodes_bottom_up(nodes)

        logger.info(f"正在为 {len(all_nodes)} 个聚类节点生成摘要...")

        # 逐层处理（自底向上）
        current_level = 1
        while True:
            level_nodes = [n for n in all_nodes if n.level == current_level]
            if not level_nodes:
                break

            logger.info(f"正在为第 {current_level} 层的 {len(level_nodes)} 个节点生成摘要")

            # 准备聚类摘要提示词
            prompts = []
            for node in level_nodes:
                child_summaries = self._get_child_summaries(node, doc_map)
                prompt = CLUSTER_SUMMARY_PROMPT.format(summaries=child_summaries)
                prompts.append((prompt, node.node_id))

            # 生成摘要
            if prompts:
                results = await self.llm.batch_generate(prompts)
                for i, node in enumerate(level_nodes):
                    node.summary = results[i] if i < len(results) else ""

            # 生成标签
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

        logger.info("聚类摘要生成完成")

    def _get_child_summaries(
        self, node: ClusterNode, doc_map: Dict[str, Document]
    ) -> str:
        """收集聚类节点的子节点摘要。"""
        summaries = []

        if node.children:
            for child in node.children:
                if child.summary:
                    summaries.append(f"- {child.label}: {child.summary}")
                elif child.doc_ids:
                    # 尚无摘要的叶子节点 - 使用文档标题
                    titles = []
                    for did in child.doc_ids[:5]:
                        doc = doc_map.get(did)
                        if doc:
                            titles.append(doc.title)
                    summaries.append(f"- {child.label or child.node_id}: {', '.join(titles)}")
        elif node.doc_ids:
            # 叶子聚类 - 使用文档摘要
            for did in node.doc_ids[:10]:
                if did in self._doc_summaries:
                    summaries.append(f"- {self._doc_summaries[did]}")
                else:
                    doc = doc_map.get(did)
                    if doc:
                        summaries.append(f"- {doc.title}")

        if not summaries:
            return "暂无文档。"

        return "\n".join(summaries)

    def _collect_nodes_bottom_up(self, roots: List[ClusterNode]) -> List[ClusterNode]:
        """按自底向上顺序收集所有节点（叶子优先，根最后）。"""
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
        """将原始标签清理为文件系统安全的连字符分隔形式。"""
        # 移除引号、标点和多余空格
        label = raw.strip().strip('"\'`')
        # 转为小写
        label = label.lower()
        # 将空格和下划线替换为连字符
        label = re.sub(r"[\s_]+", "-", label)
        # 移除非字母数字字符（保留连字符，保留中文拼音字母）
        label = re.sub(r"[^a-z0-9\-]", "", label)
        # 合并多个连续连字符
        label = re.sub(r"-{2,}", "-", label)
        # 去除首尾连字符
        label = label.strip("-")
        # 限制长度
        label = label[:50]

        return label or "unnamed"
