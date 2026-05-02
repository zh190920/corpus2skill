"""
Document loader - reads .txt, .md, .json, .jsonl files from a directory.
Produces a list of Document objects with content-hash-based IDs.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)


@dataclass
class Document:
    """A single document with content-hash ID.

    Attributes:
        doc_id: Content-hash-based unique identifier (first 12 hex chars).
        title: Document title (filename or extracted from JSON).
        content: Full document text.
        source: Source file path.
        metadata: Optional additional metadata.
    """

    doc_id: str
    title: str
    content: str
    source: str = ""
    metadata: dict = field(default_factory=dict)

    @staticmethod
    def compute_id(content: str) -> str:
        """Compute a content-hash-based unique identifier."""
        return hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]


def _load_txt(file_path: Path) -> List[Document]:
    """Load a .txt or .md file as a single document."""
    content = file_path.read_text(encoding="utf-8", errors="replace").strip()
    if not content:
        return []
    doc_id = Document.compute_id(content)
    title = file_path.stem.replace("-", " ").replace("_", " ").title()
    return [Document(doc_id=doc_id, title=title, content=content, source=str(file_path))]


def _load_json(file_path: Path) -> List[Document]:
    """Load a .json file. Supports both single objects and arrays."""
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
    """Load a .jsonl file (one JSON object per line)."""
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
                logger.warning(f"Skipping invalid JSON line {i} in {file_path}")
    return docs


def _parse_json_item(item: dict, default_title: str, source: str) -> Optional[Document]:
    """Parse a single JSON item into a Document."""
    if not isinstance(item, dict):
        return None

    # Support common field names
    content = item.get("contents") or item.get("content") or item.get("text") or ""
    if not content:
        return None

    title = item.get("title", default_title)
    doc_id = item.get("id", None)
    if doc_id is None:
        doc_id = Document.compute_id(content)

    metadata = {k: v for k, v in item.items() if k not in ("contents", "content", "text", "id", "title")}

    return Document(doc_id=str(doc_id)[:12], title=str(title), content=str(content), source=source, metadata=metadata)


_LOADERS = {
    ".txt": _load_txt,
    ".md": _load_txt,
    ".json": _load_json,
    ".jsonl": _load_jsonl,
}


def load_documents(input_dir: Path, max_chars: int = 8000) -> List[Document]:
    """Load all documents from a directory.

    Args:
        input_dir: Path to directory containing documents.
        max_chars: Maximum characters per document (truncation).

    Returns:
        List of Document objects.
    """
    input_dir = Path(input_dir)
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    all_docs: List[Document] = []
    seen_ids: set = set()

    # Collect all supported files
    files = sorted(
        p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in _LOADERS
    )

    logger.info(f"Found {len(files)} files in {input_dir}")

    for file_path in files:
        loader = _LOADERS.get(file_path.suffix.lower())
        if loader is None:
            continue

        try:
            docs = loader(file_path)
        except Exception as e:
            logger.error(f"Error loading {file_path}: {e}")
            continue

        for doc in docs:
            # Truncate content if needed
            if len(doc.content) > max_chars:
                doc.content = doc.content[:max_chars] + "\n[...truncated]"

            # Deduplicate by ID
            if doc.doc_id in seen_ids:
                logger.debug(f"Skipping duplicate document: {doc.doc_id}")
                continue
            seen_ids.add(doc.doc_id)
            all_docs.append(doc)

    logger.info(f"Loaded {len(all_docs)} unique documents")
    return all_docs
