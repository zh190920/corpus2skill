"""
文档加载器 - 从目录读取 .txt, .md, .json, .jsonl 文件。
生成带有内容哈希 ID 的 Document 对象列表。

支持手册感知加载模式：
- 当 group_by_manual=True 时，自动按子文件夹（手册名）分组
- 每个手册文件夹下的文档共享 manual_name 字段
- 同一手册内的文档在聚类时保持在同一技能树下

目录结构示例：
  corpus/
    支付系统手册/
      支付配置.md
      退款流程.md
    域名管理手册/
      域名解析.md
      DNS设置.md
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class Document:
    """带有内容哈希 ID 的单个文档。

    Attributes:
        doc_id: 基于内容哈希的唯一标识符（前12个十六进制字符）。
        title: 文档标题（从内容提取或文件名）。
        content: 完整文档文本。
        source: 源文件路径。
        manual_name: 所属手册名称（按文件夹分组时自动填充）。
        metadata: 可选的附加元数据。
    """

    doc_id: str
    title: str
    content: str
    source: str = ""
    manual_name: str = ""
    metadata: dict = field(default_factory=dict)

    @staticmethod
    def compute_id(content: str) -> str:
        """计算基于内容哈希的唯一标识符。"""
        return hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]


def _extract_title_from_content(content: str, fallback: str) -> str:
    """从 Markdown 内容中提取第一个标题作为文档标题。

    如果没有找到标题，使用文件名作为回退。
    """
    # 尝试匹配 Markdown 标题: # Title
    match = re.search(r'^#\s+(.+)$', content, re.MULTILINE)
    if match:
        title = match.group(1).strip()
        # 移除标题中的链接和格式
        title = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', title)  # 链接变纯文本
        title = re.sub(r'[*_`#]', '', title)  # 移除格式符号
        return title.strip()
    return fallback


def _extract_manual_name(file_path: Path, input_dir: Path) -> str:
    """根据文件路径提取手册名称。

    策略：
    1. 如果文件在 input_dir 的直接子目录中，子目录名即为手册名
    2. 如果文件在 input_dir 根目录，使用文件名前缀（首个 '-' 或 '_' 之前的部分）
    3. 如果没有分隔符，使用文件名去掉扩展名
    """
    try:
        rel_path = file_path.relative_to(input_dir)
        parts = rel_path.parts
        if len(parts) >= 2:
            # 文件在子目录中，子目录名为手册名
            return parts[0]
        else:
            # 文件在根目录，用文件名前缀
            stem = file_path.stem
            for sep in ['-', '_', '——']:
                if sep in stem:
                    return stem.split(sep)[0].strip()
            return stem
    except ValueError:
        return file_path.stem


def _load_txt(file_path: Path) -> List[Document]:
    """加载 .txt 或 .md 文件为单个文档。"""
    content = file_path.read_text(encoding="utf-8", errors="replace").strip()
    if not content:
        return []
    doc_id = Document.compute_id(content)

    # 优先从内容中提取标题，回退到文件名
    fallback = file_path.stem.replace("-", " ").replace("_", " ").title()
    title = _extract_title_from_content(content, fallback)

    return [Document(doc_id=doc_id, title=title, content=content, source=str(file_path))]


def _load_json(file_path: Path) -> List[Document]:
    """加载 .json 文件。支持单个对象和数组。"""
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        docs = []
        for i, item in enumerate(data):
            doc = _parse_json_item(item, f"{file_path.stem}[{i}]", str(file_path))
            if doc:
                docs.append(doc)
        return docs
    else:
        doc = _parse_json_item(data, file_path.stem, str(file_path))
        return [doc] if doc else []


def _load_jsonl(file_path: Path) -> List[Document]:
    """加载 .jsonl 文件（每行一个 JSON 对象）。"""
    docs = []
    with open(file_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
                doc = _parse_json_item(item, f"{file_path.stem}[{i}]", str(file_path))
                if doc:
                    docs.append(doc)
            except json.JSONDecodeError:
                logger.warning(f"跳过无效 JSON 行 {i} 在 {file_path}")
    return docs


def _parse_json_item(item: dict, default_title: str, source: str) -> Optional[Document]:
    """将单个 JSON 项解析为 Document。"""
    if not isinstance(item, dict):
        return None

    # 支持常见字段名
    content = item.get("contents") or item.get("content") or item.get("text") or ""
    if not content:
        return None

    title = item.get("title", default_title)
    doc_id = item.get("id", None)
    if doc_id is None:
        doc_id = Document.compute_id(content)

    # 如果没有显式 title，尝试从内容提取
    if "title" not in item:
        title = _extract_title_from_content(str(content), default_title)

    # 提取 manual_name（如果 JSON 中有）
    manual_name = item.get("manual_name", "")

    metadata = {k: v for k, v in item.items() if k not in ("contents", "content", "text", "id", "title", "manual_name")}

    return Document(
        doc_id=str(doc_id)[:12], title=str(title), content=str(content),
        source=source, manual_name=manual_name, metadata=metadata,
    )


_LOADERS = {
    ".txt": _load_txt,
    ".md": _load_txt,
    ".json": _load_json,
    ".jsonl": _load_jsonl,
}


def load_documents(input_dir: Path, max_chars: int = 8000) -> List[Document]:
    """从目录加载所有文档。

    Args:
        input_dir: 包含文档的目录路径。
        max_chars: 每个文档的最大字符数（截断）。

    Returns:
        Document 对象列表。
    """
    input_dir = Path(input_dir)
    if not input_dir.exists():
        raise FileNotFoundError(f"输入目录未找到: {input_dir}")

    all_docs: List[Document] = []
    seen_ids: set = set()

    # 收集所有支持的文件
    files = sorted(
        p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in _LOADERS
    )

    logger.info(f"在 {input_dir} 中找到 {len(files)} 个文件")

    for file_path in files:
        loader = _LOADERS.get(file_path.suffix.lower())
        if loader is None:
            continue

        try:
            docs = loader(file_path)
        except Exception as e:
            logger.error(f"加载 {file_path} 时出错: {e}")
            continue

        for doc in docs:
            # 如需截断内容
            if len(doc.content) > max_chars:
                doc.content = doc.content[:max_chars] + "\n[...已截断]"

            # 按 ID 去重
            if doc.doc_id in seen_ids:
                logger.debug(f"跳过重复文档: {doc.doc_id}")
                continue
            seen_ids.add(doc.doc_id)
            all_docs.append(doc)

    logger.info(f"已加载 {len(all_docs)} 个唯一文档")
    return all_docs


def load_documents_grouped(
    input_dir: Path,
    max_chars: int = 8000,
) -> Tuple[List[Document], Dict[str, List[Document]]]:
    """从目录加载文档并按手册名分组。

    手册名自动从子目录名或文件名前缀提取。
    目录结构：
        corpus/
          支付系统手册/      ← 手册名 = "支付系统手册"
            支付配置.md
            退款流程.md
          域名管理手册/      ← 手册名 = "域名管理手册"
            域名解析.md

    根目录下无子文件夹的文件，以文件名前缀作为手册名：
        corpus/
          支付-配置.md       ← 手册名 = "支付"
          支付-退款.md       ← 手册名 = "支付"
          域名-解析.md       ← 手册名 = "域名"

    Args:
        input_dir: 包含文档的目录路径。
        max_chars: 每个文档的最大字符数（截断）。

    Returns:
        (all_docs, manual_groups) 元组：
        - all_docs: 所有文档的扁平列表
        - manual_groups: {手册名: [Document, ...]} 的分组字典
    """
    input_dir = Path(input_dir)
    if not input_dir.exists():
        raise FileNotFoundError(f"输入目录未找到: {input_dir}")

    all_docs: List[Document] = []
    manual_groups: Dict[str, List[Document]] = {}
    seen_ids: set = set()

    # 收集所有支持的文件
    files = sorted(
        p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in _LOADERS
    )

    logger.info(f"在 {input_dir} 中找到 {len(files)} 个文件")

    for file_path in files:
        loader = _LOADERS.get(file_path.suffix.lower())
        if loader is None:
            continue

        try:
            docs = loader(file_path)
        except Exception as e:
            logger.error(f"加载 {file_path} 时出错: {e}")
            continue

        # 提取手册名
        manual_name = _extract_manual_name(file_path, input_dir)

        for doc in docs:
            # 如需截断内容
            if len(doc.content) > max_chars:
                doc.content = doc.content[:max_chars] + "\n[...已截断]"

            # 按 ID 去重
            if doc.doc_id in seen_ids:
                logger.debug(f"跳过重复文档: {doc.doc_id}")
                continue
            seen_ids.add(doc.doc_id)

            # 设置手册名（如果 JSON 中已有则保留，否则用路径推断的）
            if not doc.manual_name:
                doc.manual_name = manual_name

            all_docs.append(doc)

            # 按手册名分组
            if doc.manual_name not in manual_groups:
                manual_groups[doc.manual_name] = []
            manual_groups[doc.manual_name].append(doc)

    logger.info(f"已加载 {len(all_docs)} 个唯一文档，分为 {len(manual_groups)} 个手册")
    for name, docs in manual_groups.items():
        logger.info(f"  手册 [{name}]: {len(docs)} 个文档")

    return all_docs, manual_groups
