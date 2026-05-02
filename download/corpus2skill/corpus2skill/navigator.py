"""
Corpus2Skill 导航代理 - 服务阶段。

实现了在查询时导航技能层次结构的 LLM 代理。
代理有两个工具：
1. view_file(path) - 浏览 SKILL.md / INDEX.md 文件以了解结构
2. get_document(doc_id) - 根据 ID 检索完整文档文本

支持三种工具调用策略及自动降级：
- "tools": OpenAI tools 格式 (Claude, GPT 等)
- "functions": OpenAI functions 旧格式 (部分国产 API)
- "react": ReAct 纯文本格式 (任何 LLM 均可，默认推荐)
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

# --- 工具定义 ---

TOOL_DEFINITIONS = {
    "view_file": {
        "name": "view_file",
        "description": (
            "读取导航文件（SKILL.md 或 INDEX.md）来探索技能层次结构。"
            "使用此工具了解可用的主题和文档。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": (
                        "相对于 skills 目录的路径 "
                        "（例如 'skill-01-payments/SKILL.md' 或 "
                        "'skill-01-payments/group-00-billing/INDEX.md'）"
                    ),
                }
            },
            "required": ["path"],
        },
    },
    "get_document": {
        "name": "get_document",
        "description": (
            "根据文档 ID 检索文档全文。"
            "在 INDEX.md 叶子文件中找到相关文档 ID 后使用此工具。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "doc_id": {
                    "type": "string",
                    "description": "文档 ID（可在 INDEX.md 叶子文件中找到）",
                }
            },
            "required": ["doc_id"],
        },
    },
}

# --- 系统提示词 ---

NAVIGATION_SYSTEM_PROMPT_BASE = """你是一个知识导航代理。你的任务是在分层技能目录中查找相关文档来回答用户的问题。

## 导航策略

1. **从宏观开始**：阅读顶层技能描述，确定哪个技能领域与问题相关。
2. **逐层深入**：阅读相关技能的 SKILL.md，然后导航到子分组。
3. **查找文档**：在叶子层级，INDEX.md 文件列出了文档 ID 及标题/描述。
4. **获取证据**：使用 get_document 检索有价值的文档全文。
5. **必要时回溯**：如果某个分支不包含相关信息，返回探索其他分支。
6. **跨分支综合**：如果答案跨越多个主题，探索多个分支并综合证据。

## 回答规则

- 你的回答中的每一个事实陈述都必须基于检索到的文档。
- 不要编造文档中未找到的信息。
- 对关键陈述引用文档 ID。
- 回答要简明扼要。
- 如果找不到相关信息，请明确说明。
"""

# ReAct 风格系统提示词，用于不支持原生工具调用的 LLM
REACT_SYSTEM_PROMPT = NAVIGATION_SYSTEM_PROMPT_BASE + """

## 可用工具

你有两个工具：

1. **view_file(path)**：读取导航文件（SKILL.md 或 INDEX.md）来了解结构并找到相关文档。
2. **get_document(doc_id)**：根据 ID 检索文档全文。

## 如何调用工具

要调用工具，请输出以下格式的 JSON 代码块：

```tool
{"name": "view_file", "arguments": {"path": "skill-01-payments/SKILL.md"}}
```

或

```tool
{"name": "get_document", "arguments": {"doc_id": "abc123"}}
```

你每次只能调用一个工具。每次工具调用后，你将看到结果。
然后你可以调用另一个工具或提供最终答案。

当你收集到足够的信息后，直接提供最终答案，不再包含任何工具调用代码块。
"""


class NavigatorAgent:
    """LLM 代理，通过导航技能层次结构来回答查询。

    支持三种工具调用策略：
    - "tools": OpenAI chat completions tools 格式
    - "functions": OpenAI chat completions functions 格式（旧版）
    - "react": ReAct 纯文本解析（通用回退，推荐用于国产 API）

    策略为 "auto" 时，自动检测最佳格式。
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
        """从 documents.json 加载文档存储。"""
        docs_path = self.config.output_dir / "documents.json"
        if docs_path.exists():
            with open(docs_path, "r", encoding="utf-8") as f:
                self.doc_store = json.load(f)
            logger.info(f"已加载 {len(self.doc_store)} 个文档")
        else:
            logger.warning(f"文档存储未找到: {docs_path}")

    def _load_skill_metadata(self):
        """从顶层目录加载技能元数据（名称 + 描述）。"""
        if not self.skills_dir.exists():
            logger.warning(f"技能目录未找到: {self.skills_dir}")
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

        logger.info(f"已加载 {len(self.skill_metadata)} 个技能元数据")

    @staticmethod
    def _parse_frontmatter(content: str) -> dict:
        """从 Markdown 文件解析 YAML frontmatter。"""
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

    # --- 工具实现 ---

    def view_file(self, path: str) -> str:
        """读取导航文件（SKILL.md 或 INDEX.md）。"""
        full_path = self.skills_dir / path

        if full_path.is_dir():
            skill_md = full_path / "SKILL.md"
            index_md = full_path / "INDEX.md"
            if skill_md.exists():
                full_path = skill_md
            elif index_md.exists():
                full_path = index_md
            else:
                return f"错误：在目录 '{path}' 中未找到导航文件"

        if not full_path.exists():
            return f"错误：文件未找到: {path}"

        if not str(full_path).startswith(str(self.skills_dir)):
            return f"错误：访问被拒绝 - 路径超出技能目录"

        try:
            return full_path.read_text(encoding="utf-8")
        except Exception as e:
            return f"读取文件错误: {e}"

    def get_document(self, doc_id: str) -> str:
        """根据 ID 检索完整文档文本。"""
        doc = self.doc_store.get(doc_id)
        if not doc:
            for key, value in self.doc_store.items():
                if key.startswith(doc_id):
                    doc = value
                    break

        if not doc:
            return f"错误：文档未找到: {doc_id}"

        return f"文档 ID: {doc['doc_id']}\n标题: {doc['title']}\n\n{doc['content']}"

    def execute_tool(self, name: str, arguments: dict) -> str:
        """根据名称执行工具。"""
        if name == "view_file":
            return self.view_file(arguments.get("path", ""))
        elif name == "get_document":
            return self.get_document(arguments.get("doc_id", ""))
        else:
            return f"错误：未知工具 '{name}'"

    # --- 策略检测 ---

    async def _detect_strategy(self) -> str:
        """自动检测 API 支持哪种工具调用策略。

        按顺序尝试: react(默认) -> tools -> functions
        优先使用 react，因为它对国产 API 兼容性最好。
        """
        if self._detected_strategy:
            return self._detected_strategy

        strategy = self.config.tool_strategy
        if strategy != "auto":
            self._detected_strategy = strategy
            logger.info(f"使用配置的工具策略: {strategy}")
            return strategy

        logger.info("自动检测工具调用策略...")

        # 尝试一个最小请求来测试 API 兼容性
        session = await self._get_session()
        test_messages = [
            {"role": "system", "content": "你是一个有帮助的助手。"},
            {"role": "user", "content": "你好"},
        ]

        # 策略1: 先测试 tools 格式（OpenAI 标准）
        try:
            payload = {
                "model": self.config.llm_model,
                "messages": test_messages,
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "test",
                            "description": "测试",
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
                    logger.info("检测到策略: tools（OpenAI tools 格式）")
                    return "tools"
                else:
                    body = await resp.text()
                    logger.debug(f"tools 格式被拒绝: {resp.status} {body[:200]}")
        except Exception as e:
            logger.debug(f"tools 格式失败: {e}")

        # 策略2: 测试 functions 格式（旧版 OpenAI / 部分国产 API）
        try:
            payload = {
                "model": self.config.llm_model,
                "messages": test_messages,
                "functions": [
                    {
                        "name": "test",
                        "description": "测试",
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
                    logger.info("检测到策略: functions（旧版格式）")
                    return "functions"
                else:
                    body = await resp.text()
                    logger.debug(f"functions 格式被拒绝: {resp.status} {body[:200]}")
        except Exception as e:
            logger.debug(f"functions 格式失败: {e}")

        # 策略3: ReAct（始终可用，推荐用于国产 API）
        self._detected_strategy = "react"
        logger.info("检测到策略: react（纯文本工具调用）- 推荐用于国产 API")
        return "react"

    # --- LLM 调用方法 ---

    async def _call_llm_raw(self, payload: dict) -> Tuple[int, str]:
        """原始 LLM API 调用。返回 (状态码, 响应体)。"""
        session = await self._get_session()
        try:
            async with session.post(
                f"{self.config.llm_base_url.rstrip('/')}/chat/completions",
                json=payload,
            ) as resp:
                body = await resp.text()
                return resp.status, body
        except Exception as e:
            logger.error(f"LLM 请求异常: {e}")
            return 0, str(e)

    async def _call_llm_with_tools(self, messages: list) -> Optional[dict]:
        """使用 OpenAI tools 格式调用 LLM。"""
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
            logger.warning(f"tools 格式失败 ({status}): {body[:200]}")
            return None
        return self._parse_openai_response(body)

    async def _call_llm_with_functions(self, messages: list) -> Optional[dict]:
        """使用 OpenAI functions（旧版）格式调用 LLM。"""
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
        # 清理消息（functions 模式不支持 tool_calls/tool_call_id）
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
            logger.warning(f"functions 格式失败 ({status}): {body[:200]}")
            return None
        return self._parse_openai_response(body, mode="functions")

    async def _call_llm_react(self, messages: list) -> Optional[dict]:
        """使用 ReAct 纯文本格式调用 LLM（通用回退，推荐国产 API 使用）。"""
        clean_messages = self._clean_messages_for_react(messages)
        payload = {
            "model": self.config.llm_model,
            "messages": clean_messages,
            "temperature": self.config.llm_temperature,
            "max_tokens": self.config.llm_max_tokens,
        }
        status, body = await self._call_llm_raw(payload)
        if status != 200:
            logger.error(f"react 格式失败 ({status}): {body[:200]}")
            return None
        return self._parse_react_response(body)

    async def _call_llm(self, messages: list) -> Optional[dict]:
        """使用检测到的/自动选择的策略调用 LLM。"""
        strategy = await self._detect_strategy()

        if strategy == "tools":
            result = await self._call_llm_with_tools(messages)
        elif strategy == "functions":
            result = await self._call_llm_with_functions(messages)
        else:
            result = await self._call_llm_react(messages)

        # 如果 tools/functions 失败，自动降级到 react
        if result is None and strategy != "react":
            logger.warning(f"策略 '{strategy}' 调用失败，自动降级到 react...")
            self._detected_strategy = "react"
            # 重新构建系统提示词
            if messages and messages[0].get("role") == "system":
                messages[0] = {"role": "system", "content": REACT_SYSTEM_PROMPT}
            result = await self._call_llm_react(messages)

        return result

    # --- 响应解析 ---

    def _parse_openai_response(self, body: str, mode: str = "tools") -> Optional[dict]:
        """解析 OpenAI 格式的响应（tools 和 functions 模式均适用）。"""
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

            # 解析 tool_calls（tools 模式）或 function_call（functions 模式）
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
            logger.error(f"解析 OpenAI 响应失败: {e}")
            return None

    def _parse_react_response(self, body: str) -> Optional[dict]:
        """解析 ReAct 风格的响应，从文本中提取工具调用。

        查找 ```tool ... ``` 代码块或内联 JSON 工具调用。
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

            # 提取工具调用
            # 模式1: ```tool\n{...}\n```
            tool_blocks = re.findall(r"```tool\s*\n(.*?)\n```", content, re.DOTALL)
            # 模式2: ```json\n{"name": "...", "arguments": ...}\n```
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

            # 模式3: 内联工具调用，如: view_file("skill-01/SKILL.md")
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

            # 清理内容：移除最终答案中的工具调用代码块
            if result["tool_calls"]:
                cleaned = content
                cleaned = re.sub(r"```tool\s*\n.*?\n```", "", cleaned, flags=re.DOTALL)
                cleaned = re.sub(r"```json\s*\n.*?\n```", "", cleaned, flags=re.DOTALL)
                result["content"] = cleaned.strip()

            return result
        except (json.JSONDecodeError, KeyError, IndexError) as e:
            logger.error(f"解析 ReAct 响应失败: {e}")
            return None

    # --- 消息清理 ---

    def _clean_messages_for_functions(self, messages: list) -> list:
        """为 functions 模式清理消息。

        - 将 'tool' 角色替换为 'user' 角色
        - 从 assistant 消息中移除 tool_calls
        - 移除 tool_call_id
        """
        cleaned = []
        for msg in messages:
            role = msg.get("role", "")
            if role == "tool":
                cleaned.append({
                    "role": "user",
                    "content": f"[工具结果] {msg.get('content', '')}",
                })
            elif role == "assistant":
                content = msg.get("content", "") or ""
                # 如果有工具调用，用文本描述
                if msg.get("tool_calls"):
                    tool_descs = []
                    for tc in msg["tool_calls"]:
                        fname = tc["function"]["name"]
                        fargs = tc["function"]["arguments"]
                        tool_descs.append(f"调用 {fname}({json.dumps(fargs, ensure_ascii=False)})")
                    content = content + "\n" + "\n".join(tool_descs) if content else "\n".join(tool_descs)
                cleaned.append({"role": "assistant", "content": content})
            else:
                cleaned.append({"role": role, "content": msg.get("content", "")})
        return cleaned

    def _clean_messages_for_react(self, messages: list) -> list:
        """为 ReAct 模式清理消息。

        将工具角色替换为自然文本格式。
        """
        cleaned = []
        for msg in messages:
            role = msg.get("role", "")
            if role == "tool":
                cleaned.append({
                    "role": "user",
                    "content": f"[工具结果]\n{msg.get('content', '')}",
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

    # --- 代理循环 ---

    async def answer_query(self, query: str) -> dict:
        """通过导航技能层次结构来回答查询。"""
        start = time.time()

        strategy = await self._detect_strategy()
        skill_overview = self._build_skill_overview()

        # 根据策略选择系统提示词
        if strategy == "react":
            system_prompt = REACT_SYSTEM_PROMPT
        else:
            system_prompt = NAVIGATION_SYSTEM_PROMPT_BASE + (
                "\n\n## 可用工具\n\n"
                "你有两个工具：**view_file(path)** 和 **get_document(doc_id)**。"
                "使用它们来导航技能层次结构并检索文档。\n"
            )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"## 可用技能\n\n{skill_overview}\n\n## 用户问题\n\n{query}"},
        ]

        turn = 0
        documents_retrieved = []
        total_input_tokens = 0
        total_output_tokens = 0

        while turn < self.config.max_turns:
            turn += 1
            logger.info(f"导航轮次 {turn}/{self.config.max_turns} [策略={strategy}]")

            response = await self._call_llm(messages)
            if not response:
                logger.warning("LLM 调用失败，尝试回退策略...")
                # 尝试 react 作为最终回退
                if strategy != "react":
                    self._detected_strategy = "react"
                    strategy = "react"
                    messages[0] = {"role": "system", "content": REACT_SYSTEM_PROMPT}
                    continue
                break

            assistant_content = response.get("content", "")
            total_input_tokens += response.get("input_tokens", 0)
            total_output_tokens += response.get("output_tokens", 0)
            tool_calls = response.get("tool_calls", [])
            finish_reason = response.get("finish_reason", "")

            # 检查代理是否完成
            if not tool_calls:
                messages.append({"role": "assistant", "content": assistant_content})
                break

            # 检查停止原因
            if finish_reason == "stop" and not tool_calls:
                messages.append({"role": "assistant", "content": assistant_content})
                break

            # 记录带工具调用的 assistant 消息
            if strategy == "tools":
                messages.append({
                    "role": "assistant",
                    "content": assistant_content or None,
                    "tool_calls": tool_calls,
                })
            elif strategy == "functions":
                # functions 模式：在 assistant 消息中添加 function_call
                if tool_calls:
                    tc = tool_calls[0]  # functions 模式通常一次只支持一个调用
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
                # ReAct 模式
                messages.append({"role": "assistant", "content": assistant_content})

            # 执行工具调用
            for tc in tool_calls:
                func_name = tc["function"]["name"]
                func_args = tc["function"]["arguments"]

                logger.info(f"  工具调用: {func_name}({json.dumps(func_args, ensure_ascii=False)[:100]})")

                result = self.execute_tool(func_name, func_args)

                if func_name == "get_document" and not result.startswith("错误"):
                    doc_id = func_args.get("doc_id", "")
                    documents_retrieved.append(doc_id)

                # 将工具结果添加到消息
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
                    # ReAct：作为用户消息添加
                    messages.append({
                        "role": "user",
                        "content": f"[{func_name} 工具结果]\n{result}",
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
        """为代理构建可用技能的简要概览。"""
        lines = ["以下技能可供导航：\n"]
        for i, meta in enumerate(self.skill_metadata):
            name = meta.get("name", f"技能-{i+1}")
            desc = meta.get("description", "无描述")
            n_docs = meta.get("num_documents", "?")
            path = meta.get("path", "")
            lines.append(f"{i+1}. **{name}** ({n_docs} 个文档) - {desc}")
            lines.append(f"   路径: `{path}/SKILL.md`")

        lines.append("\n从阅读 SKILL.md 文件开始探索技能的子分组。")
        return "\n".join(lines)

    @staticmethod
    def _extract_answer(messages: list) -> str:
        """从消息历史中提取最终答案。"""
        for msg in reversed(messages):
            if msg.get("role") == "assistant" and msg.get("content"):
                content = msg["content"]
                # 清理最终答案中的 ReAct 工具代码块
                content = re.sub(r"```tool\s*\n.*?\n```", "", content, flags=re.DOTALL)
                content = re.sub(r"```json\s*\n.*?\n```", "", content, flags=re.DOTALL)
                return content.strip()

        return "未能生成答案。"


async def answer_query(
    query: str,
    skills_dir: Path,
    output_dir: Path,
    config: Optional[ServeConfig] = None,
) -> dict:
    """使用导航代理回答查询的便捷函数。"""
    if config is None:
        config = ServeConfig(skills_dir=skills_dir, output_dir=output_dir)

    agent = NavigatorAgent(config)
    try:
        result = await agent.answer_query(query)
    finally:
        await agent.close()

    return result
