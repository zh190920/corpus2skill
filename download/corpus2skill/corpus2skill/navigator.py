"""
Corpus2Skill Navigator Agent - Serve Phase.

Implements the LLM agent that navigates the skill hierarchy at query time.
The agent has two tools:
1. view_file(path) - Browse SKILL.md / INDEX.md files to understand structure
2. get_document(doc_id) - Retrieve full document text by ID

Supports progressive disclosure, targeted backtracking, and cross-branch synthesis.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import aiohttp

from .config import ServeConfig

logger = logging.getLogger(__name__)

# --- System Prompt ---

NAVIGATION_SYSTEM_PROMPT = """You are a knowledge navigation agent. Your task is to find relevant documents in a hierarchical skill directory to answer the user's question.

## Available Tools

You have two tools:

1. **view_file(path)**: Read a navigation file (SKILL.md or INDEX.md) to understand the structure and find relevant documents.
   - Start with the top-level skill directories to understand what topics are available.
   - Drill down into relevant sub-groups by reading their INDEX.md files.
   - Each file lists sub-groups or document IDs with brief descriptions.

2. **get_document(doc_id)**: Retrieve the full text of a document by its ID.
   - Use this once you've identified relevant document IDs from INDEX.md files.
   - You can call this multiple times for different documents.

## Navigation Strategy

1. **Start broad**: Read the top-level skill descriptions to identify which skill domain is relevant.
2. **Drill down**: Read the SKILL.md of the relevant skill, then navigate into sub-groups.
3. **Find documents**: At the leaf level, INDEX.md files list document IDs with titles/descriptions.
4. **Retrieve evidence**: Use get_document to retrieve full text of promising documents.
5. **Backtrack if needed**: If a branch doesn't contain relevant information, go back and explore other branches.
6. **Cross-branch synthesis**: If the answer spans multiple topics, explore multiple branches and combine evidence.

## Answer Rules

- Every factual claim in your answer MUST be grounded in a retrieved document.
- Do NOT fabricate information not found in the documents.
- Cite the document ID for key claims.
- Be concise and direct.
- If you cannot find relevant information, say so explicitly.
"""


class NavigatorAgent:
    """LLM agent that navigates the skill hierarchy to answer queries.

    Implements the serve-time behavior from the paper:
    - Progressive disclosure via skill metadata
    - Two tools: view_file and get_document
    - Directed backtracking and cross-branch synthesis
    - Grounding enforcement
    """

    def __init__(self, config: ServeConfig):
        self.config = config
        self.skills_dir = config.skills_dir
        self.doc_store: Dict[str, dict] = {}
        self.skill_metadata: List[dict] = []
        self._session: Optional[aiohttp.ClientSession] = None
        self._load_doc_store()
        self._load_skill_metadata()

    def _load_doc_store(self):
        """Load the document store from documents.json."""
        docs_path = self.config.output_dir / "documents.json"
        if docs_path.exists():
            with open(docs_path, "r", encoding="utf-8") as f:
                self.doc_store = json.load(f)
            logger.info(f"Loaded {len(self.doc_store)} documents from store")
        else:
            logger.warning(f"Document store not found: {docs_path}")

    def _load_skill_metadata(self):
        """Load skill metadata (name + description) from top-level directories."""
        if not self.skills_dir.exists():
            logger.warning(f"Skills directory not found: {self.skills_dir}")
            return

        for skill_dir in sorted(self.skills_dir.iterdir()):
            if not skill_dir.is_dir():
                continue
            skill_md = skill_dir / "SKILL.md"
            if skill_md.exists():
                content = skill_md.read_text(encoding="utf-8")
                metadata = self._parse_frontmatter(content)
                metadata["path"] = str(skill_dir.name)
                self.skill_metadata.append(metadata)

        logger.info(f"Loaded {len(self.skill_metadata)} skill metadata entries")

    @staticmethod
    def _parse_frontmatter(content: str) -> dict:
        """Parse YAML frontmatter from a markdown file."""
        if content.startswith("---"):
            parts = content.split("---", 2)
            if len(parts) >= 3:
                try:
                    import yaml
                    return yaml.safe_load(parts[1]) or {}
                except Exception:
                    pass
        return {}

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=180.0),
                headers={
                    "Authorization": f"Bearer {self.config.llm_api_key}",
                    "Content-Type": "application/json",
                },
            )
        return self._session

    async def close(self):
        if self._session and not self._session.closed:
            await self._session.close()

    # --- Tool Implementations ---

    def view_file(self, path: str) -> str:
        """Read a navigation file (SKILL.md or INDEX.md).

        Args:
            path: Relative path from skills directory (e.g., "skill-01-wix-commerce/SKILL.md")
                  or just a directory name (assumes SKILL.md or INDEX.md).
        """
        # Resolve the full path
        full_path = self.skills_dir / path

        # If path is a directory, try SKILL.md first, then INDEX.md
        if full_path.is_dir():
            skill_md = full_path / "SKILL.md"
            index_md = full_path / "INDEX.md"
            if skill_md.exists():
                full_path = skill_md
            elif index_md.exists():
                full_path = index_md
            else:
                return f"Error: No navigation file found in directory '{path}'"

        if not full_path.exists():
            return f"Error: File not found: {path}"

        if not str(full_path).startswith(str(self.skills_dir)):
            return f"Error: Access denied - path outside skills directory"

        try:
            return full_path.read_text(encoding="utf-8")
        except Exception as e:
            return f"Error reading file: {e}"

    def get_document(self, doc_id: str) -> str:
        """Retrieve full document text by ID.

        Args:
            doc_id: Document identifier (from INDEX.md).
        """
        doc = self.doc_store.get(doc_id)
        if not doc:
            # Try partial match
            for key, value in self.doc_store.items():
                if key.startswith(doc_id):
                    doc = value
                    break

        if not doc:
            return f"Error: Document not found: {doc_id}"

        return f"Document ID: {doc['doc_id']}\nTitle: {doc['title']}\n\n{doc['content']}"

    # --- Agent Loop ---

    async def answer_query(self, query: str) -> dict:
        """Answer a query by navigating the skill hierarchy.

        Args:
            query: User's natural language question.

        Returns:
            Dict with keys: answer, turns, documents_retrieved, tokens_used, elapsed
        """
        start = time.time()

        # Build initial context with skill overview
        skill_overview = self._build_skill_overview()

        messages = [
            {"role": "system", "content": NAVIGATION_SYSTEM_PROMPT},
            {"role": "user", "content": f"## Available Skills\n\n{skill_overview}\n\n## User Question\n\n{query}"},
        ]

        turn = 0
        documents_retrieved = []
        total_input_tokens = 0
        total_output_tokens = 0

        while turn < self.config.max_turns:
            turn += 1
            logger.info(f"Navigation turn {turn}/{self.config.max_turns}")

            # Call LLM
            response = await self._call_llm(messages)
            if not response:
                break

            assistant_content = response.get("content", "")
            total_input_tokens += response.get("input_tokens", 0)
            total_output_tokens += response.get("output_tokens", 0)

            # Check for tool calls
            tool_calls = response.get("tool_calls", [])

            if not tool_calls:
                # No tool calls - agent is done, extract answer
                messages.append({"role": "assistant", "content": assistant_content})
                break

            # Process tool calls
            messages.append({"role": "assistant", "content": assistant_content, "tool_calls": tool_calls})

            for tc in tool_calls:
                func_name = tc["function"]["name"]
                func_args = tc["function"]["arguments"]

                # Execute tool
                if func_name == "view_file":
                    path = func_args.get("path", "")
                    result = self.view_file(path)
                elif func_name == "get_document":
                    doc_id = func_args.get("doc_id", "")
                    result = self.get_document(doc_id)
                    if not result.startswith("Error"):
                        documents_retrieved.append(doc_id)
                else:
                    result = f"Error: Unknown tool {func_name}"

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.get("id", ""),
                    "content": result,
                })

        # Extract final answer
        answer = self._extract_answer(messages)

        elapsed = time.time() - start
        return {
            "answer": answer,
            "turns": turn,
            "documents_retrieved": documents_retrieved,
            "input_tokens": total_input_tokens,
            "output_tokens": total_output_tokens,
            "elapsed": elapsed,
        }

    async def _call_llm(self, messages: list) -> Optional[dict]:
        """Call the LLM with function calling support."""
        session = await self._get_session()

        # Define tools
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "view_file",
                    "description": "Read a navigation file (SKILL.md or INDEX.md) to explore the skill hierarchy. Use this to understand what topics and documents are available.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {
                                "type": "string",
                                "description": "Relative path from skills directory (e.g., 'skill-01-payments/SKILL.md' or 'skill-01-payments/group-00-billing/INDEX.md')",
                            }
                        },
                        "required": ["path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_document",
                    "description": "Retrieve the full text of a document by its ID. Use this after finding relevant document IDs in INDEX.md files.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "doc_id": {
                                "type": "string",
                                "description": "The document ID (found in INDEX.md leaf files)",
                            }
                        },
                        "required": ["doc_id"],
                    },
                },
            },
        ]

        payload = {
            "model": self.config.llm_model,
            "messages": messages,
            "tools": tools,
            "temperature": self.config.llm_temperature,
            "max_tokens": self.config.llm_max_tokens,
        }

        try:
            async with session.post(
                f"{self.config.llm_base_url.rstrip('/')}/chat/completions",
                json=payload,
            ) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    choice = data["choices"][0]
                    message = choice["message"]

                    result = {
                        "content": message.get("content", "") or "",
                        "tool_calls": [],
                        "input_tokens": data.get("usage", {}).get("prompt_tokens", 0),
                        "output_tokens": data.get("usage", {}).get("completion_tokens", 0),
                    }

                    # Parse tool calls
                    if message.get("tool_calls"):
                        for tc in message["tool_calls"]:
                            func = tc.get("function", {})
                            try:
                                args = json.loads(func.get("arguments", "{}"))
                            except json.JSONDecodeError:
                                args = {}
                            result["tool_calls"].append({
                                "id": tc.get("id", ""),
                                "function": {
                                    "name": func.get("name", ""),
                                    "arguments": args,
                                },
                            })

                    return result
                else:
                    text = await resp.text()
                    logger.error(f"LLM API error {resp.status}: {text[:200]}")
                    return None

        except Exception as e:
            logger.error(f"LLM call failed: {e}")
            return None

    def _build_skill_overview(self) -> str:
        """Build a concise overview of available skills for the agent."""
        lines = ["The following skills are available for navigation:\n"]
        for i, meta in enumerate(self.skill_metadata):
            name = meta.get("name", f"skill-{i+1}")
            desc = meta.get("description", "No description")
            n_docs = meta.get("num_documents", "?")
            path = meta.get("path", "")
            lines.append(f"{i+1}. **{name}** ({n_docs} docs) - {desc}")
            lines.append(f"   Path: `{path}/SKILL.md`")

        lines.append("\nStart by reading a SKILL.md file to explore a skill's sub-groups.")
        return "\n".join(lines)

    @staticmethod
    def _extract_answer(messages: list) -> str:
        """Extract the final answer from the message history."""
        # Find the last assistant message without tool calls
        for msg in reversed(messages):
            if msg.get("role") == "assistant" and msg.get("content"):
                return msg["content"]

        # Fallback: return last assistant content
        for msg in reversed(messages):
            if msg.get("role") == "assistant":
                return msg.get("content", "No answer generated.")

        return "No answer generated."


async def answer_query(
    query: str,
    skills_dir: Path,
    output_dir: Path,
    config: Optional[ServeConfig] = None,
) -> dict:
    """Convenience function to answer a query using the navigation agent.

    Args:
        query: User's natural language question.
        skills_dir: Path to the compiled skills directory.
        output_dir: Path to the output directory (contains documents.json).
        config: Optional serve configuration.

    Returns:
        Dict with answer, turns, documents_retrieved, etc.
    """
    if config is None:
        config = ServeConfig(skills_dir=skills_dir, output_dir=output_dir)

    agent = NavigatorAgent(config)
    try:
        result = await agent.answer_query(query)
    finally:
        await agent.close()

    return result
