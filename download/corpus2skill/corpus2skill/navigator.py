"""
Corpus2Skill Navigator Agent - Serve Phase.

Implements the LLM agent that navigates the skill hierarchy at query time.
The agent has two tools:
1. view_file(path) - Browse SKILL.md / INDEX.md files to understand structure
2. get_document(doc_id) - Retrieve full document text by ID

Supports three tool-calling strategies with automatic fallback:
- "tools": OpenAI tools format (Claude, GPT, etc.)
- "functions": OpenAI functions legacy format (some Chinese APIs)
- "react": ReAct-style text parsing (works with ANY LLM)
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

# --- Tool Definitions ---

TOOL_DEFINITIONS = {
    "view_file": {
        "name": "view_file",
        "description": (
            "Read a navigation file (SKILL.md or INDEX.md) to explore the skill hierarchy. "
            "Use this to understand what topics and documents are available."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": (
                        "Relative path from skills directory "
                        "(e.g., 'skill-01-payments/SKILL.md' or "
                        "'skill-01-payments/group-00-billing/INDEX.md')"
                    ),
                }
            },
            "required": ["path"],
        },
    },
    "get_document": {
        "name": "get_document",
        "description": (
            "Retrieve the full text of a document by its ID. "
            "Use this after finding relevant document IDs in INDEX.md files."
        ),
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
}

# --- System Prompts ---

NAVIGATION_SYSTEM_PROMPT_BASE = """You are a knowledge navigation agent. Your task is to find relevant documents in a hierarchical skill directory to answer the user's question.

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

# ReAct-style system prompt for LLMs that don't support native tool calling
REACT_SYSTEM_PROMPT = NAVIGATION_SYSTEM_PROMPT_BASE + """

## Available Tools

You have two tools:

1. **view_file(path)**: Read a navigation file (SKILL.md or INDEX.md) to understand the structure and find relevant documents.
2. **get_document(doc_id)**: Retrieve the full text of a document by its ID.

## How to Call Tools

To call a tool, output a JSON block in the following format:

```tool
{"name": "view_file", "arguments": {"path": "skill-01-payments/SKILL.md"}}
```

or

```tool
{"name": "get_document", "arguments": {"doc_id": "abc123"}}
```

You can call one tool at a time. After each tool call, you will see the result.
Then you can call another tool or provide your final answer.

When you have gathered enough information, provide your final answer WITHOUT any tool call blocks.
"""


class NavigatorAgent:
    """LLM agent that navigates the skill hierarchy to answer queries.

    Supports three tool-calling strategies:
    - "tools": OpenAI chat completions tools format
    - "functions": OpenAI chat completions functions format (legacy)
    - "react": ReAct-style text parsing (universal fallback)

    With strategy="auto", automatically detects the best format.
    """

    def __init__(self, config: ServeConfig):
        self.config = config
        self.skills_dir = config.skills_dir
        self.doc_store: Dict[str, dict] = {}
        self.skill_metadata: List[dict] = []
        self._session: Optional[aiohttp.ClientSession] = None
        self._detected_strategy: Optional[str] = None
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
        """Read a navigation file (SKILL.md or INDEX.md)."""
        full_path = self.skills_dir / path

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
        """Retrieve full document text by ID."""
        doc = self.doc_store.get(doc_id)
        if not doc:
            for key, value in self.doc_store.items():
                if key.startswith(doc_id):
                    doc = value
                    break

        if not doc:
            return f"Error: Document not found: {doc_id}"

        return f"Document ID: {doc['doc_id']}\nTitle: {doc['title']}\n\n{doc['content']}"

    def execute_tool(self, name: str, arguments: dict) -> str:
        """Execute a tool by name with given arguments."""
        if name == "view_file":
            return self.view_file(arguments.get("path", ""))
        elif name == "get_document":
            return self.get_document(arguments.get("doc_id", ""))
        else:
            return f"Error: Unknown tool '{name}'"

    # --- Strategy Detection ---

    async def _detect_strategy(self) -> str:
        """Auto-detect which tool calling strategy the API supports.

        Tries in order: tools -> functions -> react
        """
        if self._detected_strategy:
            return self._detected_strategy

        strategy = self.config.tool_strategy
        if strategy != "auto":
            self._detected_strategy = strategy
            logger.info(f"Using configured tool strategy: {strategy}")
            return strategy

        logger.info("Auto-detecting tool calling strategy...")

        # Try a minimal request with each format
        session = await self._get_session()
        test_messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello"},
        ]

        # Strategy 1: tools format
        try:
            payload = {
                "model": self.config.llm_model,
                "messages": test_messages,
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "test",
                            "description": "test",
                            "parameters": {"type": "object", "properties": {}},
                        },
                    }
                ],
                "max_tokens": 5,
            }
            async with session.post(
                f"{self.config.llm_base_url.rstrip('/')}/chat/completions",
                json=payload,
            ) as resp:
                if resp.status == 200:
                    self._detected_strategy = "tools"
                    logger.info("Detected strategy: tools (OpenAI tools format)")
                    return "tools"
                else:
                    body = await resp.text()
                    logger.debug(f"tools format rejected: {resp.status} {body[:200]}")
        except Exception as e:
            logger.debug(f"tools format failed: {e}")

        # Strategy 2: functions format (legacy)
        try:
            payload = {
                "model": self.config.llm_model,
                "messages": test_messages,
                "functions": [
                    {
                        "name": "test",
                        "description": "test",
                        "parameters": {"type": "object", "properties": {}},
                    }
                ],
                "max_tokens": 5,
            }
            async with session.post(
                f"{self.config.llm_base_url.rstrip('/')}/chat/completions",
                json=payload,
            ) as resp:
                if resp.status == 200:
                    self._detected_strategy = "functions"
                    logger.info("Detected strategy: functions (legacy format)")
                    return "functions"
                else:
                    body = await resp.text()
                    logger.debug(f"functions format rejected: {resp.status} {body[:200]}")
        except Exception as e:
            logger.debug(f"functions format failed: {e}")

        # Strategy 3: ReAct (always works)
        self._detected_strategy = "react"
        logger.info("Detected strategy: react (text-based tool calling)")
        return "react"

    # --- LLM Call Methods ---

    async def _call_llm_raw(self, payload: dict) -> Tuple[int, str]:
        """Raw LLM API call. Returns (status_code, response_body)."""
        session = await self._get_session()
        async with session.post(
            f"{self.config.llm_base_url.rstrip('/')}/chat/completions",
            json=payload,
        ) as resp:
            body = await resp.text()
            return resp.status, body

    async def _call_llm_with_tools(self, messages: list) -> Optional[dict]:
        """Call LLM using OpenAI tools format."""
        tools = [
            {"type": "function", "function": TOOL_DEFINITIONS["view_file"]},
            {"type": "function", "function": TOOL_DEFINITIONS["get_document"]},
        ]
        payload = {
            "model": self.config.llm_model,
            "messages": messages,
            "tools": tools,
            "temperature": self.config.llm_temperature,
            "max_tokens": self.config.llm_max_tokens,
        }
        status, body = await self._call_llm_raw(payload)
        if status != 200:
            logger.warning(f"tools format failed ({status}): {body[:200]}")
            return None
        return self._parse_openai_response(body)

    async def _call_llm_with_functions(self, messages: list) -> Optional[dict]:
        """Call LLM using OpenAI functions (legacy) format."""
        functions = [
            {
                "name": TOOL_DEFINITIONS["view_file"]["name"],
                "description": TOOL_DEFINITIONS["view_file"]["description"],
                "parameters": TOOL_DEFINITIONS["view_file"]["parameters"],
            },
            {
                "name": TOOL_DEFINITIONS["get_document"]["name"],
                "description": TOOL_DEFINITIONS["get_document"]["description"],
                "parameters": TOOL_DEFINITIONS["get_document"]["parameters"],
            },
        ]
        # Strip tool_calls/tool_call_id from messages (not supported in functions mode)
        clean_messages = self._clean_messages_for_functions(messages)
        payload = {
            "model": self.config.llm_model,
            "messages": clean_messages,
            "functions": functions,
            "temperature": self.config.llm_temperature,
            "max_tokens": self.config.llm_max_tokens,
        }
        status, body = await self._call_llm_raw(payload)
        if status != 200:
            logger.warning(f"functions format failed ({status}): {body[:200]}")
            return None
        return self._parse_openai_response(body, mode="functions")

    async def _call_llm_react(self, messages: list) -> Optional[dict]:
        """Call LLM using ReAct-style text parsing (universal fallback)."""
        clean_messages = self._clean_messages_for_react(messages)
        payload = {
            "model": self.config.llm_model,
            "messages": clean_messages,
            "temperature": self.config.llm_temperature,
            "max_tokens": self.config.llm_max_tokens,
        }
        status, body = await self._call_llm_raw(payload)
        if status != 200:
            logger.error(f"react format failed ({status}): {body[:200]}")
            return None
        return self._parse_react_response(body)

    async def _call_llm(self, messages: list) -> Optional[dict]:
        """Call LLM with the detected/auto-selected strategy."""
        strategy = await self._detect_strategy()

        if strategy == "tools":
            return await self._call_llm_with_tools(messages)
        elif strategy == "functions":
            return await self._call_llm_with_functions(messages)
        elif strategy == "react":
            return await self._call_llm_react(messages)
        else:
            return await self._call_llm_react(messages)

    # --- Response Parsing ---

    def _parse_openai_response(self, body: str, mode: str = "tools") -> Optional[dict]:
        """Parse OpenAI-format response (works for both tools and functions modes)."""
        try:
            data = json.loads(body)
            choice = data["choices"][0]
            message = choice["message"]

            result = {
                "content": message.get("content", "") or "",
                "tool_calls": [],
                "input_tokens": data.get("usage", {}).get("prompt_tokens", 0),
                "output_tokens": data.get("usage", {}).get("completion_tokens", 0),
                "finish_reason": choice.get("finish_reason", ""),
            }

            # Parse tool_calls (tools mode) or function_call (functions mode)
            if mode == "tools" and message.get("tool_calls"):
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
            elif mode == "functions" and message.get("function_call"):
                func = message["function_call"]
                try:
                    args = json.loads(func.get("arguments", "{}"))
                except json.JSONDecodeError:
                    args = {}
                result["tool_calls"].append({
                    "id": "fc_0",
                    "function": {
                        "name": func.get("name", ""),
                        "arguments": args,
                    },
                })

            return result
        except (json.JSONDecodeError, KeyError, IndexError) as e:
            logger.error(f"Failed to parse OpenAI response: {e}")
            return None

    def _parse_react_response(self, body: str) -> Optional[dict]:
        """Parse ReAct-style response, extracting tool calls from text.

        Looks for ```tool ... ``` blocks or inline JSON tool calls.
        """
        try:
            data = json.loads(body)
            choice = data["choices"][0]
            message = choice["message"]
            content = message.get("content", "") or ""

            result = {
                "content": content,
                "tool_calls": [],
                "input_tokens": data.get("usage", {}).get("prompt_tokens", 0),
                "output_tokens": data.get("usage", {}).get("completion_tokens", 0),
                "finish_reason": choice.get("finish_reason", ""),
            }

            # Extract tool calls from content
            # Pattern 1: ```tool\n{...}\n```
            tool_blocks = re.findall(r"```tool\s*\n(.*?)\n```", content, re.DOTALL)
            # Pattern 2: ```json\n{"name": "...", "arguments": ...}\n```
            if not tool_blocks:
                tool_blocks = re.findall(r"```json\s*\n(.*?)\n```", content, re.DOTALL)

            for block in tool_blocks:
                try:
                    tool_call = json.loads(block.strip())
                    name = tool_call.get("name", "")
                    arguments = tool_call.get("arguments", {})
                    if name:
                        result["tool_calls"].append({
                            "id": f"react_{len(result['tool_calls'])}",
                            "function": {"name": name, "arguments": arguments},
                        })
                except json.JSONDecodeError:
                    continue

            # Pattern 3: Inline tool call like: view_file("skill-01/SKILL.md")
            if not result["tool_calls"]:
                inline_match = re.search(
                    r'(?:call_)?(view_file|get_document)\s*\(\s*["\']([^"\']+)["\']\s*\)',
                    content,
                )
                if inline_match:
                    name = inline_match.group(1)
                    if name == "view_file":
                        result["tool_calls"].append({
                            "id": "react_0",
                            "function": {"name": "view_file", "arguments": {"path": inline_match.group(2)}},
                        })
                    elif name == "get_document":
                        result["tool_calls"].append({
                            "id": "react_0",
                            "function": {"name": "get_document", "arguments": {"doc_id": inline_match.group(2)}},
                        })

            # Clean content: remove tool call blocks for final answer extraction
            if result["tool_calls"]:
                cleaned = content
                cleaned = re.sub(r"```tool\s*\n.*?\n```", "", cleaned, flags=re.DOTALL)
                cleaned = re.sub(r"```json\s*\n.*?\n```", "", cleaned, flags=re.DOTALL)
                result["content"] = cleaned.strip()

            return result
        except (json.JSONDecodeError, KeyError, IndexError) as e:
            logger.error(f"Failed to parse ReAct response: {e}")
            return None

    # --- Message Cleaning ---

    def _clean_messages_for_functions(self, messages: list) -> list:
        """Clean messages for functions mode.

        - Replace 'tool' role with 'user' role
        - Remove tool_calls from assistant messages
        - Remove tool_call_id
        """
        cleaned = []
        for msg in messages:
            role = msg.get("role", "")
            if role == "tool":
                cleaned.append({
                    "role": "user",
                    "content": f"[Tool Result] {msg.get('content', '')}",
                })
            elif role == "assistant":
                content = msg.get("content", "") or ""
                # If there were tool calls, describe them in text
                if msg.get("tool_calls"):
                    tool_descs = []
                    for tc in msg["tool_calls"]:
                        fname = tc["function"]["name"]
                        fargs = tc["function"]["arguments"]
                        tool_descs.append(f"Calling {fname}({json.dumps(fargs, ensure_ascii=False)})")
                    content = content + "\n" + "\n".join(tool_descs) if content else "\n".join(tool_descs)
                cleaned.append({"role": "assistant", "content": content})
            else:
                cleaned.append({"role": role, "content": msg.get("content", "")})
        return cleaned

    def _clean_messages_for_react(self, messages: list) -> list:
        """Clean messages for ReAct mode.

        Replace tool roles with natural text format.
        """
        cleaned = []
        for msg in messages:
            role = msg.get("role", "")
            if role == "tool":
                cleaned.append({
                    "role": "user",
                    "content": f"[Tool Result]\n{msg.get('content', '')}",
                })
            elif role == "assistant":
                content = msg.get("content", "") or ""
                if msg.get("tool_calls"):
                    for tc in msg["tool_calls"]:
                        fname = tc["function"]["name"]
                        fargs = tc["function"]["arguments"]
                        content += f"\n```tool\n{json.dumps({'name': fname, 'arguments': fargs}, ensure_ascii=False)}\n```"
                cleaned.append({"role": "assistant", "content": content})
            else:
                cleaned.append({"role": role, "content": msg.get("content", "")})
        return cleaned

    # --- Agent Loop ---

    async def answer_query(self, query: str) -> dict:
        """Answer a query by navigating the skill hierarchy."""
        start = time.time()

        strategy = await self._detect_strategy()
        skill_overview = self._build_skill_overview()

        # Choose system prompt based on strategy
        if strategy == "react":
            system_prompt = REACT_SYSTEM_PROMPT
        else:
            system_prompt = NAVIGATION_SYSTEM_PROMPT_BASE + (
                "\n\n## Available Tools\n\n"
                "You have two tools: **view_file(path)** and **get_document(doc_id)**. "
                "Use them to navigate the skill hierarchy and retrieve documents.\n"
            )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"## Available Skills\n\n{skill_overview}\n\n## User Question\n\n{query}"},
        ]

        turn = 0
        documents_retrieved = []
        total_input_tokens = 0
        total_output_tokens = 0

        while turn < self.config.max_turns:
            turn += 1
            logger.info(f"Navigation turn {turn}/{self.config.max_turns} [strategy={strategy}]")

            response = await self._call_llm(messages)
            if not response:
                logger.warning("LLM call failed, attempting fallback strategy...")
                # Try react as ultimate fallback
                if strategy != "react":
                    self._detected_strategy = "react"
                    strategy = "react"
                    system_msg = messages[0]
                    messages[0] = {"role": "system", "content": REACT_SYSTEM_PROMPT}
                    continue
                break

            assistant_content = response.get("content", "")
            total_input_tokens += response.get("input_tokens", 0)
            total_output_tokens += response.get("output_tokens", 0)
            tool_calls = response.get("tool_calls", [])
            finish_reason = response.get("finish_reason", "")

            # Check if agent is done
            if not tool_calls:
                messages.append({"role": "assistant", "content": assistant_content})
                break

            # Check stop reason - some APIs use "stop" to indicate tool calls are done
            if finish_reason == "stop" and not tool_calls:
                messages.append({"role": "assistant", "content": assistant_content})
                break

            # Record assistant message with tool calls
            if strategy == "tools":
                messages.append({
                    "role": "assistant",
                    "content": assistant_content or None,
                    "tool_calls": tool_calls,
                })
            elif strategy == "functions":
                # Functions mode: add function_call to assistant message
                if tool_calls:
                    tc = tool_calls[0]  # functions mode typically supports one call at a time
                    messages.append({
                        "role": "assistant",
                        "content": assistant_content or None,
                        "function_call": {
                            "name": tc["function"]["name"],
                            "arguments": json.dumps(tc["function"]["arguments"], ensure_ascii=False),
                        },
                    })
                else:
                    messages.append({"role": "assistant", "content": assistant_content})
            else:
                # ReAct mode
                messages.append({"role": "assistant", "content": assistant_content})

            # Execute tool calls
            for tc in tool_calls:
                func_name = tc["function"]["name"]
                func_args = tc["function"]["arguments"]

                logger.info(f"  Tool call: {func_name}({json.dumps(func_args, ensure_ascii=False)[:100]})")

                result = self.execute_tool(func_name, func_args)

                if func_name == "get_document" and not result.startswith("Error"):
                    doc_id = func_args.get("doc_id", "")
                    documents_retrieved.append(doc_id)

                # Add tool result to messages
                if strategy == "tools":
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.get("id", ""),
                        "content": result,
                    })
                elif strategy == "functions":
                    messages.append({
                        "role": "function",
                        "name": func_name,
                        "content": result,
                    })
                else:
                    # ReAct: just add as user message
                    messages.append({
                        "role": "user",
                        "content": f"[Tool Result for {func_name}]\n{result}",
                    })

        answer = self._extract_answer(messages)
        elapsed = time.time() - start

        return {
            "answer": answer,
            "turns": turn,
            "strategy": strategy,
            "documents_retrieved": documents_retrieved,
            "input_tokens": total_input_tokens,
            "output_tokens": total_output_tokens,
            "elapsed": elapsed,
        }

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
        for msg in reversed(messages):
            if msg.get("role") == "assistant" and msg.get("content"):
                content = msg["content"]
                # Clean up ReAct tool blocks from final answer
                content = re.sub(r"```tool\s*\n.*?\n```", "", content, flags=re.DOTALL)
                content = re.sub(r"```json\s*\n.*?\n```", "", content, flags=re.DOTALL)
                return content.strip()

        return "No answer generated."


async def answer_query(
    query: str,
    skills_dir: Path,
    output_dir: Path,
    config: Optional[ServeConfig] = None,
) -> dict:
    """Convenience function to answer a query using the navigation agent."""
    if config is None:
        config = ServeConfig(skills_dir=skills_dir, output_dir=output_dir)

    agent = NavigatorAgent(config)
    try:
        result = await agent.answer_query(query)
    finally:
        await agent.close()

    return result
