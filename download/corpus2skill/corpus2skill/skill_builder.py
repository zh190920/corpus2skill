"""
Skill tree builder - materializes the cluster hierarchy as navigable files.

Creates the filesystem structure:
- skills/
  - skill-XX-label/
    - SKILL.md          (root level: skill overview + sub-group listing)
    - group-XX-label/
      - INDEX.md        (mid level: subgroup or document listing)
      - group-XX-label/
        - INDEX.md      (leaf level: document IDs + titles)
  - documents.json       (full document store, keyed by doc_id)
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
    """Builds the navigable skill tree from clustered hierarchy.

    Materializes the hierarchy as:
    - SKILL.md files at root level (skill directories)
    - INDEX.md files at mid/leaf levels (group directories)
    - documents.json for full-text retrieval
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
        """Build the complete skill tree.

        Args:
            roots: Top-level cluster nodes.
            documents: All documents.

        Returns:
            Path to the skills directory.
        """
        self.skills_dir.mkdir(parents=True, exist_ok=True)

        # Write documents store
        self._write_documents_json(documents)

        # Build each skill tree
        for root in roots:
            self._skill_counter += 1
            skill_label = root.label or f"skill-{self._skill_counter:02d}"
            skill_dir_name = f"skill-{self._skill_counter:02d}-{skill_label}"
            skill_dir = self.skills_dir / skill_dir_name

            self._build_skill_dir(root, skill_dir, is_root=True)

        logger.info(f"Skill tree built: {self._skill_counter} skills in {self.skills_dir}")
        return self.skills_dir

    def _build_skill_dir(self, node: ClusterNode, target_dir: Path, is_root: bool = False):
        """Recursively build a skill or group directory."""
        target_dir.mkdir(parents=True, exist_ok=True)

        if is_root:
            # Write SKILL.md
            self._write_skill_md(node, target_dir)
        else:
            # Write INDEX.md
            self._write_index_md(node, target_dir)

        # Recurse into children
        for i, child in enumerate(node.children):
            child_label = child.label or f"group-{i:02d}"
            child_dir_name = f"group-{i:02d}-{child_label}"
            child_dir = target_dir / child_dir_name

            if child.children:
                # Mid-level node with sub-groups
                self._build_skill_dir(child, child_dir, is_root=False)
            elif self.compact and not child.children and child.doc_ids:
                # Compact mode: merge leaf into parent INDEX.md
                pass
            else:
                # Leaf node
                self._build_leaf_dir(child, child_dir)

    def _build_leaf_dir(self, node: ClusterNode, target_dir: Path):
        """Build a leaf-level directory with INDEX.md listing documents."""
        target_dir.mkdir(parents=True, exist_ok=True)
        self._write_index_md(node, target_dir, is_leaf=True)

    def _write_skill_md(self, node: ClusterNode, skill_dir: Path):
        """Write SKILL.md for a root-level skill directory."""
        frontmatter = {
            "name": f"skill-{self._skill_counter:02d}-{node.label or 'unnamed'}",
            "description": node.summary or f"Documents about {node.label or 'various topics'}",
            "level": node.level,
            "num_documents": node.num_documents,
        }

        lines = [
            "---",
            yaml.dump(frontmatter, default_flow_style=False, allow_unicode=True).strip(),
            "---",
            "",
            "## Contents",
            "",
        ]

        if node.children:
            # List sub-groups
            lines.append("### Sub-groups (directories)")
            for i, child in enumerate(node.children):
                child_label = child.label or f"group-{i:02d}"
                child_dir = f"group-{i:02d}-{child_label}"
                n_docs = child.num_documents
                desc = child.summary[:80] + "..." if child.summary and len(child.summary) > 80 else (child.summary or "No description")
                lines.append(f"- `{child_dir}/` ({n_docs} docs): {desc}")
            lines.append("")
            lines.append("### Navigation Instructions")
            lines.append("- Read sub-group INDEX.md files to find relevant documents")
        elif node.doc_ids:
            # Root node that is also a leaf (flat skill)
            lines.append(f"### Documents ({len(node.doc_ids)} items)")
            for doc_id in node.doc_ids:
                summary = self.doc_summaries.get(doc_id, "")
                title = summary[:60] if summary else doc_id
                lines.append(f"- `{doc_id}`: {title}")
            lines.append("")
            lines.append("### Navigation Instructions")
            lines.append("- Use `get_document(doc_id)` to retrieve full document text")
        else:
            lines.append("### Navigation Instructions")
            lines.append("- No documents or sub-groups available")

        lines.append("")

        skill_md = skill_dir / "SKILL.md"
        skill_md.write_text("\n".join(lines), encoding="utf-8")
        logger.debug(f"Wrote {skill_md}")

    def _write_index_md(self, node: ClusterNode, target_dir: Path, is_leaf: bool = False):
        """Write INDEX.md for a mid-level or leaf group directory."""
        frontmatter = {
            "name": node.node_id,
            "description": node.summary or f"Documents about {node.label or 'various topics'}",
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
            # Mid-level: list sub-groups
            lines.append("### Sub-groups (directories)")
            for i, child in enumerate(node.children):
                child_label = child.label or f"group-{i:02d}"
                child_dir = f"group-{i:02d}-{child_label}"
                n_docs = child.num_documents
                desc = child.summary[:80] + "..." if child.summary and len(child.summary) > 80 else (child.summary or "No description")
                lines.append(f"- `{child_dir}/` ({n_docs} docs): {desc}")
            lines.append("")
            lines.append("### Navigation Instructions")
            lines.append("- Read sub-group INDEX.md files for more detail")
        else:
            # Leaf level: list documents
            lines.append(f"### Documents ({len(node.doc_ids)} items)")
            for doc_id in node.doc_ids:
                summary = self.doc_summaries.get(doc_id, "")
                title = summary[:60] if summary else doc_id
                lines.append(f"- `{doc_id}`: {title}")
            lines.append("")
            lines.append("### Navigation Instructions")
            lines.append("- Use `get_document(doc_id)` to retrieve full document text")

        index_md = target_dir / "INDEX.md"
        index_md.write_text("\n".join(lines), encoding="utf-8")
        logger.debug(f"Wrote {index_md}")

    def _write_documents_json(self, documents: List[Document]):
        """Write the document store (documents.json)."""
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
        logger.info(f"Wrote {len(doc_store)} documents to {output_path}")
