"""
技能树构建器 - 将聚类层次结构物化为可导航的文件。

支持两种模式：
1. 传统模式（build）：所有文档混合构建技能树
2. 手册模式（build_manual_aware）：按手册分组构建，每个手册独立技能树

文件系统结构（手册模式）：
- skills/
  - manual-XX-手册名/           ← 每个手册一个顶层目录
    - SKILL.md                  (手册概览 + 手册内子分组列表)
    - group-XX-label/
      - INDEX.md
    - documents.json            (仅本手册内的文档，分片存储)
  - MANUAL_INDEX.json           (手册索引：手册名→关键词→路径)
- documents.json                (全局文档存储，可选)
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from .clustering import ClusterNode
from .loader import Document

logger = logging.getLogger(__name__)


class SkillBuilder:
    """从聚类层次结构构建可导航的技能树。"""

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

    # ── 手册模式构建 ──

    def build_manual_aware(
        self,
        manual_roots: Dict[str, List[ClusterNode]],
        manual_groups: Dict[str, List[Document]],
        all_documents: List[Document],
    ) -> Path:
        """按手册分组构建技能树。

        每个手册生成一个独立的顶层技能目录，内含手册专属的 SKILL.md
        和分片 documents.json。

        Args:
            manual_roots: {手册名: [ClusterNode]} 的聚类结果。
            manual_groups: {手册名: [Document]} 的文档分组。
            all_documents: 所有文档（用于生成全局 documents.json）。

        Returns:
            技能目录的路径。
        """
        self.skills_dir.mkdir(parents=True, exist_ok=True)

        for manual_name, roots in manual_roots.items():
            self._skill_counter += 1
            manual_label = self._sanitize_label(manual_name)
            skill_dir_name = f"manual-{self._skill_counter:02d}-{manual_label}"
            skill_dir = self.skills_dir / skill_dir_name

            # 构建手册内技能树
            for i, root in enumerate(roots):
                if len(roots) == 1:
                    # 单根节点：直接作为手册的 SKILL.md
                    self._build_manual_skill_dir(root, skill_dir, manual_name)
                else:
                    # 多根节点：每个根作为子分组
                    if i == 0:
                        skill_dir.mkdir(parents=True, exist_ok=True)
                    child_label = root.label or f"group-{i:02d}"
                    child_dir_name = f"group-{i:02d}-{child_label}"
                    child_dir = skill_dir / child_dir_name
                    self._build_skill_dir(root, child_dir, is_root=False)

            # 写入手册专属的 documents.json（分片存储）
            manual_docs = manual_groups.get(manual_name, [])
            self._write_manual_documents_json(manual_docs, skill_dir)

            # 如果多根节点，写一个顶层 SKILL.md
            if len(roots) > 1:
                self._write_multi_root_skill_md(roots, skill_dir, manual_name)

            logger.info(f"  手册 [{manual_name}] 技能树已构建: {skill_dir_name}")

        # 写入全局 documents.json（向后兼容）
        self._write_documents_json(all_documents)

        logger.info(f"技能树已构建: {self._skill_counter} 个手册在 {self.skills_dir}")
        return self.skills_dir

    def _build_manual_skill_dir(
        self, node: ClusterNode, skill_dir: Path, manual_name: str
    ):
        """构建手册级技能目录（单根节点模式）。"""
        skill_dir.mkdir(parents=True, exist_ok=True)
        self._write_manual_skill_md(node, skill_dir, manual_name)

        # 递归子节点
        for i, child in enumerate(node.children):
            child_label = child.label or f"group-{i:02d}"
            child_dir_name = f"group-{i:02d}-{child_label}"
            child_dir = skill_dir / child_dir_name

            if child.children:
                self._build_skill_dir(child, child_dir, is_root=False)
            elif self.compact and not child.children and child.doc_ids:
                pass
            else:
                self._build_leaf_dir(child, child_dir)

    def _write_manual_skill_md(
        self, node: ClusterNode, skill_dir: Path, manual_name: str
    ):
        """为手册目录写入 SKILL.md（含手册名和关键词信息）。"""
        frontmatter = {
            "name": manual_name,
            "description": node.summary or f"《{manual_name}》手册文档集",
            "level": node.level,
            "num_documents": node.num_documents,
            "manual_name": manual_name,
        }

        lines = [
            "---",
            yaml.dump(frontmatter, default_flow_style=False, allow_unicode=True).strip(),
            "---",
            "",
            f"## 《{manual_name}》",
            "",
        ]

        if node.summary:
            lines.append(f"> {node.summary}")
            lines.append("")

        if node.children:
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
            lines.append(f"### 文档 ({len(node.doc_ids)} 项)")
            for doc_id in node.doc_ids:
                summary = self.doc_summaries.get(doc_id, "")
                title = summary[:60] if summary else doc_id
                lines.append(f"- `{doc_id}`: {title}")
            lines.append("")
            lines.append("### 导航说明")
            lines.append("- 使用 `get_document(doc_id)` 检索文档全文")

        lines.append("")
        skill_md = skill_dir / "SKILL.md"
        skill_md.write_text("\n".join(lines), encoding="utf-8")
        logger.debug(f"已写入 {skill_md}")

    def _write_multi_root_skill_md(
        self, roots: List[ClusterNode], skill_dir: Path, manual_name: str
    ):
        """为多根节点的手册写顶层 SKILL.md。"""
        total_docs = sum(r.num_documents for r in roots)
        frontmatter = {
            "name": manual_name,
            "description": f"《{manual_name}》手册文档集，包含 {len(roots)} 个主题分组",
            "level": max(r.level for r in roots) + 1 if roots else 1,
            "num_documents": total_docs,
            "manual_name": manual_name,
        }

        lines = [
            "---",
            yaml.dump(frontmatter, default_flow_style=False, allow_unicode=True).strip(),
            "---",
            "",
            f"## 《{manual_name}》",
            "",
            f"本手册包含 {total_docs} 个文档，分为 {len(roots)} 个主题分组。",
            "",
            "### 子分组（目录）",
        ]

        for i, root in enumerate(roots):
            child_label = root.label or f"group-{i:02d}"
            child_dir = f"group-{i:02d}-{child_label}"
            n_docs = root.num_documents
            desc = root.summary[:80] + "..." if root.summary and len(root.summary) > 80 else (root.summary or "无描述")
            lines.append(f"- `{child_dir}/` ({n_docs} 个文档): {desc}")

        lines.append("")
        lines.append("### 导航说明")
        lines.append("- 阅读子分组的 INDEX.md 文件以查找相关文档")
        lines.append("")

        skill_md = skill_dir / "SKILL.md"
        skill_md.write_text("\n".join(lines), encoding="utf-8")

    def _write_manual_documents_json(self, docs: List[Document], skill_dir: Path):
        """写入手册专属的分片 documents.json。"""
        doc_store = {}
        for doc in docs:
            doc_store[doc.doc_id] = {
                "doc_id": doc.doc_id,
                "title": doc.title,
                "content": doc.content,
                "source": doc.source,
                "manual_name": doc.manual_name,
            }

        output_path = skill_dir / "documents.json"
        output_path.write_text(
            json.dumps(doc_store, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        logger.debug(f"已写入 {len(doc_store)} 个文档到 {output_path}")

    # ── 传统模式构建（保持向后兼容）──

    def build(self, roots: List[ClusterNode], documents: List[Document]) -> Path:
        """构建完整的技能树（传统混合模式）。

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
            self._write_skill_md(node, target_dir)
        else:
            self._write_index_md(node, target_dir)

        for i, child in enumerate(node.children):
            child_label = child.label or f"group-{i:02d}"
            child_dir_name = f"group-{i:02d}-{child_label}"
            child_dir = target_dir / child_dir_name

            if child.children:
                self._build_skill_dir(child, child_dir, is_root=False)
            elif self.compact and not child.children and child.doc_ids:
                pass
            else:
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
            lines.append(f"### 文档 ({len(node.doc_ids)} 项)")
            for doc_id in node.doc_ids:
                summary = self.doc_summaries.get(doc_id, "")
                title = summary[:60] if summary else doc_id
                lines.append(f"- `{doc_id}`: {title}")
            lines.append("")
            lines.append("### 导航说明")
            lines.append("- 使用 `get_document(doc_id)` 检索文档全文")

        lines.append("")
        skill_md = skill_dir / "SKILL.md"
        skill_md.write_text("\n".join(lines), encoding="utf-8")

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

    def _write_documents_json(self, documents: List[Document]):
        """写入全局文档存储（documents.json）。"""
        doc_store = {}
        for doc in documents:
            doc_store[doc.doc_id] = {
                "doc_id": doc.doc_id,
                "title": doc.title,
                "content": doc.content,
                "source": doc.source,
                "manual_name": doc.manual_name,
            }

        output_path = self.output_dir / "documents.json"
        output_path.write_text(json.dumps(doc_store, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info(f"已写入 {len(doc_store)} 个文档到 {output_path}")

    @staticmethod
    def _sanitize_label(text: str) -> str:
        """将文本转为文件系统安全标签。"""
        label = text.strip()
        label = re.sub(r'[\\/:*?"<>|]', '', label)
        label = re.sub(r'\s+', '-', label)
        label = re.sub(r'[^a-zA-Z0-9\u4e00-\u9fff\-]', '', label)
        return label[:50] or "unnamed"
