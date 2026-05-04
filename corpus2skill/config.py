"""
Corpus2Skill 编译和服务阶段的配置数据类。

支持两种模式：
1. 传统模式（group_by_manual=False）：所有文档混合聚类
2. 手册模式（group_by_manual=True）：先按手册名分组，再在每个手册内聚类，
   导航时先按手册名关键词筛选，再在匹配手册内导航

两阶段导航架构：
- Stage 1: 按手册名关键词筛选（精确 + 模糊匹配）
- Stage 2: 每个匹配的手册启动一个 SubAgent 并行导航
- 结果汇总: 合并各 SubAgent 的检索结果，生成综合答案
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
        group_by_manual: 是否按手册名分组。True 时，每个子文件夹视为一本手册，
            手册内的文档保持在同一技能树下，导航时先按手册名筛选。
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
    group_by_manual: bool = True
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

    支持两阶段并行导航：
    - Stage 1: 按手册名关键词筛选（精确 + 模糊匹配）
    - Stage 2: 每个匹配手册启动独立 SubAgent 并行导航
    - 结果汇总: 合并所有 SubAgent 的检索结果，LLM 综合答案

    Attributes:
        skills_dir: 包含编译后技能树的目录。
        output_dir: 基础输出目录（包含 MANUAL_INDEX.json / documents.json）。
        llm_base_url: OpenAI 兼容 API 基础 URL。
        llm_api_key: LLM 调用的 API 密钥。
        llm_model: 导航代理的模型名称。
        llm_temperature: 代理生成的温度。
        llm_max_tokens: 每次代理响应的最大 token 数。
        max_turns: 每个 SubAgent 的最大导航轮次。
        max_documents: 每次查询检索的最大文档数（各 SubAgent 合计）。
        tool_strategy: 工具调用策略: "auto" | "tools" | "functions" | "react"
        manual_keyword_match: 是否启用手册名关键词筛选（Stage 1）。
            True 时先按手册名筛选再导航，False 时直接在所有手册中导航。
        manual_match_threshold: 手册名关键词匹配的最低分数阈值（0-1）。
            分数低于此阈值的手册不会进入 Stage 2。
        max_manuals_to_navigate: 单次查询最多导航的手册数量（即最大 SubAgent 数）。
        subagent_parallel: 是否启用并行 SubAgent 导航。
            True 时每个匹配手册启动独立 SubAgent 并行执行，
            False 时在单一 Agent 中串行浏览所有匹配手册。
        aggregation_strategy: 多 SubAgent 结果汇总策略。
            "llm_merge": 用 LLM 合并各 SubAgent 答案生成综合答案
            "concat": 简单拼接各 SubAgent 答案
            "best": 选择匹配分数最高手册的答案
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
    tool_strategy: str = "auto"
    # 手册关键词筛选配置
    manual_keyword_match: bool = True
    manual_match_threshold: float = 0.15
    max_manuals_to_navigate: int = 3
    # 并行 SubAgent 配置
    subagent_parallel: bool = True
    aggregation_strategy: str = "llm_merge"

    def __post_init__(self):
        self.skills_dir = Path(self.skills_dir)
        self.output_dir = Path(self.output_dir)
        if self.llm_api_key is None:
            self.llm_api_key = os.environ.get("LLM_API_KEY", "ollama")
