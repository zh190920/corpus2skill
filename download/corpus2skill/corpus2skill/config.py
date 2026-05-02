"""
Configuration dataclasses for Corpus2Skill compile and serve phases.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class CompileConfig:
    """Configuration for the offline compilation pipeline.

    Attributes:
        input_dir: Directory containing source documents (.txt, .md, .json, .jsonl).
        output_dir: Directory to write the compiled skill tree.
        branching_ratio: Target number of children per cluster node (p in paper).
        max_top_clusters: Maximum number of top-level skill clusters (K in paper).
        min_cluster_size: Minimum cluster size; smaller clusters are merged.
        max_doc_chars: Maximum characters per document (truncation).
        embed_backend: Embedding backend - "tfidf" (local, no GPU) or "sentence" (needs torch).
        embed_model: Sentence-transformer model name (only used when embed_backend="sentence").
        embed_dim: Output embedding dimension (for TF-IDF + SVD backend).
        llm_base_url: OpenAI-compatible API base URL for LLM calls.
        llm_api_key: API key for LLM calls. Falls back to LLM_API_KEY env var.
        llm_model: Model name for LLM summarization / labeling.
        llm_max_concurrent: Max concurrent LLM API calls (async semaphore).
        llm_temperature: Temperature for LLM generation.
        llm_max_tokens: Max tokens per LLM response.
        compact: If True, merge leaf INDEX.md into parent to reduce file count.
    """

    input_dir: Path = Path("./corpus")
    output_dir: Path = Path("./c2s_output")
    branching_ratio: int = 10
    max_top_clusters: int = 8
    min_cluster_size: int = 3
    max_doc_chars: int = 8000
    embed_backend: str = "tfidf"
    embed_model: str = "all-MiniLM-L6-v2"
    embed_dim: int = 256
    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: Optional[str] = None
    llm_model: str = "qwen2.5:7b"
    llm_max_concurrent: int = 16
    llm_temperature: float = 0.3
    llm_max_tokens: int = 1024
    compact: bool = False

    def __post_init__(self):
        self.input_dir = Path(self.input_dir)
        self.output_dir = Path(self.output_dir)
        if self.llm_api_key is None:
            self.llm_api_key = os.environ.get("LLM_API_KEY", "ollama")


@dataclass
class ServeConfig:
    """Configuration for the online serve (navigation) phase.

    Attributes:
        skills_dir: Directory containing compiled skill tree.
        output_dir: Base output directory (contains documents.json).
        llm_base_url: OpenAI-compatible API base URL.
        llm_api_key: API key for LLM calls.
        llm_model: Model name for the navigation agent.
        llm_temperature: Temperature for agent generation.
        llm_max_tokens: Max tokens per agent response.
        max_turns: Maximum agent navigation turns per query.
        max_documents: Maximum documents to retrieve per query.
    """

    skills_dir: Path = Path("./c2s_output/skills")
    output_dir: Path = Path("./c2s_output")
    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: Optional[str] = None
    llm_model: str = "qwen2.5:7b"
    llm_temperature: float = 0.3
    llm_max_tokens: int = 2048
    max_turns: int = 10
    max_documents: int = 5
    # Tool calling strategy: "auto" | "tools" | "functions" | "react"
    # auto = try tools -> functions -> react (自动降级)
    # tools = OpenAI tools 格式 (Claude, GPT, 等)
    # functions = OpenAI functions 旧格式 (部分国产API)
    # react = ReAct 纯文本格式 (任何LLM均可)
    tool_strategy: str = "auto"

    def __post_init__(self):
        self.skills_dir = Path(self.skills_dir)
        self.output_dir = Path(self.output_dir)
        if self.llm_api_key is None:
            self.llm_api_key = os.environ.get("LLM_API_KEY", "ollama")
