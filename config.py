"""
Corpus2Skill 编译和服务阶段的配置数据类。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class CompileConfig:
    """离线编译流水线的配置。

    Attributes:
        input_dir: 包含源文档的目录（.txt, .md, .json, .jsonl）。
        output_dir: 编译后技能树的输出目录。
        branching_ratio: 每个聚类节点的目标子节点数（论文中的 p）。
        max_top_clusters: 最大顶层技能聚类数（论文中的 K）。
        min_cluster_size: 最小聚类大小；更小的聚类会被合并。
        max_doc_chars: 每个文档的最大字符数（截断）。
        embed_backend: 嵌入后端 - "tfidf"（本地，无需 GPU）或 "sentence"（需要 torch）。
        embed_model: sentence-transformer 模型名（仅在 embed_backend="sentence" 时使用）。
        embed_dim: 输出嵌入维度（用于 TF-IDF + SVD 后端）。
        language: 文档语言 - "chinese" 或 "english"，影响 TF-IDF 分词策略。
        llm_base_url: LLM 调用的 OpenAI 兼容 API 基础 URL。
        llm_api_key: LLM 调用的 API 密钥。默认回退到 LLM_API_KEY 环境变量。
        llm_model: LLM 摘要/标签的模型名称。
        llm_max_concurrent: 最大并发 LLM API 调用数（异步信号量）。
        llm_temperature: LLM 生成的温度。
        llm_max_tokens: 每次 LLM 响应的最大 token 数。
        compact: 如果为 True，将叶子 INDEX.md 合并到父级以减少文件数。
    """

    input_dir: Path = Path("./corpus")
    output_dir: Path = Path("./c2s_output")
    branching_ratio: int = 10
    max_top_clusters: int = 8
    min_cluster_size: int = 3
    max_doc_chars: int = 8000
    embed_backend: str = "tfidf"
    embed_model: str = "shibing624/text2vec-base-chinese"
    embed_dim: int = 256
    language: str = "chinese"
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
    """在线服务（导航）阶段的配置。

    Attributes:
        skills_dir: 包含编译后技能树的目录。
        output_dir: 基础输出目录（包含 documents.json）。
        llm_base_url: OpenAI 兼容 API 基础 URL。
        llm_api_key: LLM 调用的 API 密钥。
        llm_model: 导航代理的模型名称。
        llm_temperature: 代理生成的温度。
        llm_max_tokens: 每次代理响应的最大 token 数。
        max_turns: 每次查询的最大代理导航轮次。
        max_documents: 每次查询检索的最大文档数。
        tool_strategy: 工具调用策略: "auto" | "tools" | "functions" | "react"
            auto = 尝试 tools -> functions -> react（自动降级）
            tools = OpenAI tools 格式（Claude, GPT 等）
            functions = OpenAI functions 旧格式（部分国产 API）
            react = ReAct 纯文本格式（任何 LLM 均可，推荐国产 API）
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
    # 工具调用策略
    # 推荐国产 API 使用 "react"，兼容性最好
    tool_strategy: str = "auto"

    def __post_init__(self):
        self.skills_dir = Path(self.skills_dir)
        self.output_dir = Path(self.output_dir)
        if self.llm_api_key is None:
            self.llm_api_key = os.environ.get("LLM_API_KEY", "ollama")
