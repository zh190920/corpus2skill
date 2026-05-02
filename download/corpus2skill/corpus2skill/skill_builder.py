"""
技能树构建器 - 将聚类层次结构物化为可导航的文件。

创建文件系统结构：
- skills/
  - skill-XX-label/
    - SKILL.md          (根层级：技能概览 + 子分组列表)
    - group-XX-label/
      - INDEX.md        (中间层级：子分组或文档列表)
      - group-XX-label/
        - INDEX.md      (叶子层级：文档 ID + 标题)
  - documents.json       (完整文档存储，以 doc_id 为键)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from .clustering import ClusterNode
from .loader import Document

logger = logging.getLogger(__name__)


class SkillBuilder:
    """从聚类层次结构构建可导航的技能树。

    将层次结构物化为：
    - SKILL.md 文件位于根层级（技能目录）
    - INDEX.md 文件位于中间/叶子层级（分组目录）
    - documents.json 用于全文检索
    """

    def __init__(
        self,
        output_dir: Path,
        doc_summaries: Optional[Dict[str, str]] = None,
        compact: bool = False,
    ):
        self.output_dir = Path(output_dir)
        self.skills_dir = self.output_dir / "skills"
        self.doc_summaries = doc_summaries or {}
        self.compact = compact
        self._skill_counter = 0

    def build(self, roots: List[ClusterNode], documents: List[Document]) -> Path:
        """构建完整的技能树。

        Args:
            roots: 顶层聚类节点。
            documents: 所有文档。

        Returns:
            技能目录的路径。
        """
        self.skills_dir.mkdir(parents=True, exist_ok=True)

        # 写入文档存储
        self._write_documents_json(documents)

        # 构建每个技能树
        for root in roots:
            self._skill_counter += 1
            skill_label = root.label or f"skill-{self._skill_counter:02d}"
            skill_dir_name = f"skill-{self._skill_counter:02d}-{skill_label}"
            skill_dir = self.skills_dir / skill_dir_name

            self._build_skill_dir(root, skill_dir, is_root=True)

        logger.info(f"技能树已构建: {self._skill_counter} 个技能在 {self.skills_dir}")
        return self.skills_dir

    def _build_skill_dir(self, node: ClusterNode, target_dir: Path, is_root: bool = False):
        """递归构建技能或分组目录。"""
        target_dir.mkdir(parents=True, exist_ok=True)

        if is_root:
            # 写入 SKILL.md
            self._write_skill_md(node, target_dir)
        else:
            # 写入 INDEX.md
            self._write_index_md(node, target_dir)

        # 递归子节点
        for i, child in enumerate(node.children):
            child_label = child.label or f"group-{i:02d}"
            child_dir_name = f"group-{i:02d}-{child_label}"
            child_dir = target_dir / child_dir_name

            if child.children:
                # 中间层级节点，有子分组
                self._build_skill_dir(child, child_dir, is_root=False)
            elif self.compact and not child.children and child.doc_ids:
                # 紧凑模式：将叶子合并到父级 INDEX.md
                pass
            else:
                # 叶子节点
                self._build_leaf_dir(child, child_dir)

    def _build_leaf_dir(self, node: ClusterNode, target_dir: Path):
        """构建带有 INDEX.md 文档列表的叶子目录。"""
        target_dir.mkdir(parents=True, exist_ok=True)
        self._write_index_md(node, target_dir, is_leaf=True)

    def _write_skill_md(self, node: ClusterNode, skill_dir: Path):
        """为根层级技能目录写入 SKILL.md。"""
        frontmatter = {
            "name": f"skill-{self._skill_counter:02d}-{node.label or 'unnamed'}",
            "description": node.summary or f"关于 {node.label or '各种主题'} 的文档",
            "level": node.level,
            "num_documents": node.num_documents,
        }

        lines = [
            "---",
            yaml.dump(frontmatter, default_flow_style=False, allow_unicode=True).strip(),
            "---",
            "",
            "## 目录",
            "",
        ]

        if node.children:
            # 列出子分组
            lines.append("### 子分组（目录）")
            for i, child in enumerate(node.children):
                child_label = child.label or f"group-{i:02d}"
                child_dir = f"group-{i:02d}-{child_label}"
                n_docs = child.num_documents
                desc = child.summary[:80] + "..." if child.summary and len(child.summary) > 80 else (child.summary or "无描述")
                lines.append(f"- `{child_dir}/` ({n_docs} 个文档): {desc}")
            lines.append("")
            lines.append("### 导航说明")
            lines.append("- 阅读子分组的 INDEX.md 文件以查找相关文档")
        elif node.doc_ids:
            # 也是叶子的根节点（扁平技能）
            lines.append(f"### 文档 ({len(node.doc_ids)} 项)")
            for doc_id in node.doc_ids:
                summary = self.doc_summaries.get(doc_id, "")
                title = summary[:60] if summary else doc_id
                lines.append(f"- `{doc_id}`: {title}")
            lines.append("")
            lines.append("### 导航说明")
            lines.append("- 使用 `get_document(doc_id)` 检索文档全文")
        else:
            lines.append("### 导航说明")
            lines.append("- 暂无文档或子分组")

        lines.append("")

        skill_md = skill_dir / "SKILL.md"
        skill_md.write_text("\n".join(lines), encoding="utf-8")
        logger.debug(f"已写入 {skill_md}")

    def _write_index_md(self, node: ClusterNode, target_dir: Path, is_leaf: bool = False):
        """为中间层级或叶子分组目录写入 INDEX.md。"""
        frontmatter = {
            "name": node.node_id,
            "description": node.summary or f"关于 {node.label or '各种主题'} 的文档",
            "level": node.level,
            "num_documents": node.num_documents,
        }

        lines = [
            "---",
            yaml.dump(frontmatter, default_flow_style=False, allow_unicode=True).strip(),
            "---",
            "",
        ]

        if node.children:
            # 中间层级：列出子分组
            lines.append("### 子分组（目录）")
            for i, child in enumerate(node.children):
                child_label = child.label or f"group-{i:02d}"
                child_dir = f"group-{i:02d}-{child_label}"
                n_docs = child.num_documents
                desc = child.summary[:80] + "..." if child.summary and len(child.summary) > 80 else (child.summary or "无描述")
                lines.append(f"- `{child_dir}/` ({n_docs} 个文档): {desc}")
            lines.append("")
            lines.append("### 导航说明")
            lines.append("- 阅读子分组的 INDEX.md 文件以获取更多详情")
        else:
            # 叶子层级：列出文档
            lines.append(f"### 文档 ({len(node.doc_ids)} 项)")
            for doc_id in node.doc_ids:
                summary = self.doc_summaries.get(doc_id, "")
                title = summary[:60] if summary else doc_id
                lines.append(f"- `{doc_id}`: {title}")
            lines.append("")
            lines.append("### 导航说明")
            lines.append("- 使用 `get_document(doc_id)` 检索文档全文")

        index_md = target_dir / "INDEX.md"
        index_md.write_text("\n".join(lines), encoding="utf-8")
        logger.debug(f"已写入 {index_md}")

    def _write_documents_json(self, documents: List[Document]):
        """写入文档存储（documents.json）。"""
        doc_store = {}
        for doc in documents:
            doc_store[doc.doc_id] = {
                "doc_id": doc.doc_id,
                "title": doc.title,
                "content": doc.content,
                "source": doc.source,
            }

        output_path = self.output_dir / "documents.json"
        output_path.write_text(json.dumps(doc_store, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info(f"已写入 {len(doc_store)} 个文档到 {output_path}")
