"""
Corpus2Skill 导航代理 - 服务阶段。

实现了两阶段并行导航策略：
- Stage 1: 手册名关键词筛选 — 根据用户问题中的关键词匹配手册名称
- Stage 2: 每个匹配手册启动独立 SubAgent 并行导航
- 结果汇总: 合并各 SubAgent 的检索结果，生成综合答案

支持三种工具调用策略及自动降级：
- "tools": OpenAI tools 格式
- "functions": OpenAI functions 旧格式
- "react": ReAct 纯文本格式（默认推荐国产 API）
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
                        "相对于当前手册技能目录的路径 "
                        "（例如 'SKILL.md' 或 'group-00-billing/INDEX.md'）"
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

1. **从宏观开始**：阅读匹配手册的 SKILL.md，确定哪个主题分组与问题相关。
2. **逐层深入**：阅读相关分组的 INDEX.md，然后导航到子分组。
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

REACT_SYSTEM_PROMPT = NAVIGATION_SYSTEM_PROMPT_BASE + """

## 可用工具

你有两个工具：

1. **view_file(path)**：读取导航文件（SKILL.md 或 INDEX.md）来了解结构并找到相关文档。
2. **get_document(doc_id)**：根据 ID 检索文档全文。

## 如何调用工具

要调用工具，请输出以下格式的 JSON 代码块：

```tool
{"name": "view_file", "arguments": {"path": "SKILL.md"}}
```

或

```tool
{"name": "get_document", "arguments": {"doc_id": "abc123"}}
```

你每次只能调用一个工具。每次工具调用后，你将看到结果。
然后你可以调用另一个工具或提供最终答案。

当你收集到足够的信息后，直接提供最终答案，不再包含任何工具调用代码块。
"""

# 结果汇总提示词
AGGREGATION_PROMPT = """你是一个知识汇总代理。多个导航代理分别在不同手册中搜索了用户问题的答案。
请综合以下各代理的搜索结果，生成一个完整、准确、不重复的综合答案。

## 用户问题
{query}

## 各代理搜索结果

{agent_results}

## 综合答案要求

1. 综合所有代理检索到的信息，去除重复内容
2. 如果不同手册提供了不同角度的信息，按逻辑组织
3. 对关键陈述引用文档 ID 和所属手册
4. 如果某个手册的结果更相关，优先呈现
5. 答案要完整且简明扼要

综合答案:"""


# ── 手册关键词匹配器 ──

class ManualMatcher:
    """Stage 1: 根据用户问题中的关键词匹配手册名称。

    匹配策略：
    1. 精确匹配：问题中的关键词是否出现在手册名中
    2. 子串匹配：手册名的子串是否出现在问题中
    3. 拼音匹配：中文关键词的拼音是否匹配
    4. 语义相似度：基于关键词列表的 Jaccard 相似度
    """

    def __init__(self, manual_index: Dict[str, dict], threshold: float = 0.15):
        self.manual_index = manual_index
        self.threshold = threshold

    def match(self, query: str) -> List[Tuple[str, float]]:
        """根据查询匹配手册，返回 [(手册名, 匹配分数)] 列表（按分数降序）。

        Args:
            query: 用户查询文本。

        Returns:
            匹配的手册名和分数列表，分数 >= threshold。
        """
        query_lower = query.lower()
        query_chars = set(query)
        query_words = self._tokenize(query)
        results = []

        for manual_name, info in self.manual_index.items():
            score = 0.0

            # 策略1: 精确子串匹配 - 手册名是否出现在查询中
            manual_name_lower = manual_name.lower()
            for i in range(len(manual_name)):
                for length in range(2, len(manual_name) - i + 1):
                    substr = manual_name[i:i+length]
                    if len(substr) >= 2 and substr in query:
                        # 匹配长度占手册名的比例
                        ratio = len(substr) / len(manual_name)
                        score = max(score, ratio * 0.8)

            # 策略2: 查询词是否出现在手册名中
            for word in query_words:
                if len(word) >= 2 and word in manual_name_lower:
                    score = max(score, 0.6)

            # 策略3: Jaccard 相似度（查询关键词 vs 手册关键词列表）
            manual_keywords = set(k.lower() for k in info.get("keywords", []))
            if query_words and manual_keywords:
                intersection = query_words & manual_keywords
                union = query_words | manual_keywords
                jaccard = len(intersection) / len(union) if union else 0
                score = max(score, jaccard)

            # 策略4: 标题样本匹配
            for title in info.get("titles_sample", []):
                title_lower = title.lower()
                for word in query_words:
                    if len(word) >= 2 and word in title_lower:
                        score = max(score, 0.3)

            if score >= self.threshold:
                results.append((manual_name, score))

        # 按分数降序排列
        results.sort(key=lambda x: x[1], reverse=True)
        return results

    @staticmethod
    def _tokenize(text: str) -> set:
        """简单分词：提取中文字/词和英文单词。"""
        words = set()
        # 英文单词
        for w in re.findall(r'[a-zA-Z]{2,}', text):
            words.add(w.lower())
        # 中文字和双字组合
        cn_segments = re.findall(r'[\u4e00-\u9fff]+', text)
        for seg in cn_segments:
            for ch in seg:
                words.add(ch)
            for i in range(len(seg) - 1):
                words.add(seg[i:i+2])
            for i in range(len(seg) - 2):
                words.add(seg[i:i+3])
        return words


# ── SubAgent: 单手册导航代理 ──

class ManualSubAgent:
    """单手册导航 SubAgent。

    每个匹配的手册启动一个独立的 SubAgent 实例，
    仅在该手册的技能树和文档存储内导航。

    Attributes:
        manual_name: 手册名称。
        skill_dir: 手册技能目录路径。
        doc_store: 手册专属的文档存储 {doc_id: doc_info}。
        match_score: Stage 1 匹配分数。
        config: 服务配置。
        session: 共享的 aiohttp session（由父 Agent 传入或自建）。
    """

    def __init__(
        self,
        manual_name: str,
        skill_dir: Path,
        doc_store: Dict[str, dict],
        match_score: float,
        config: ServeConfig,
        session: Optional[aiohttp.ClientSession] = None,
    ):
        self.manual_name = manual_name
        self.skill_dir = skill_dir
        self.doc_store = doc_store
        self.match_score = match_score
        self.config = config
        self._session = session
        self._own_session = session is None
        self._connector: Optional[aiohttp.TCPConnector] = None
        self._detected_strategy: Optional[str] = None

    async def _get_session(self) -> aiohttp.ClientSession:
        """获取或创建 HTTP session。"""
        if self._session is None or self._session.closed:
            self._connector = aiohttp.TCPConnector(limit=32, force_close=True)
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=180.0),
                connector=self._connector,
                headers={
                    "Authorization": f"Bearer {self.config.llm_api_key}",
                    "Content-Type": "application/json",
                },
            )
        return self._session

    async def close(self):
        """关闭自建的 session。"""
        if self._own_session:
            if self._session and not self._session.closed:
                await self._session.close()
            if self._connector and not self._connector.closed:
                await self._connector.close()

    # --- 工具实现 ---

    def view_file(self, path: str) -> str:
        """读取本手册内的导航文件。"""
        full_path = self.skill_dir / path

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

        if not str(full_path).startswith(str(self.skill_dir)):
            return f"错误：访问被拒绝 - 路径超出手册目录"

        try:
            return full_path.read_text(encoding="utf-8")
        except Exception as e:
            return f"读取文件错误: {e}"

    def get_document(self, doc_id: str) -> str:
        """检索本手册内的文档全文。"""
        doc = self.doc_store.get(doc_id)
        if not doc:
            for key, value in self.doc_store.items():
                if key.startswith(doc_id):
                    doc = value
                    break

        if not doc:
            return f"错误：文档未找到: {doc_id}"

        return f"文档 ID: {doc['doc_id']}\n标题: {doc['title']}\n所属手册: {self.manual_name}\n\n{doc['content']}"

    def execute_tool(self, name: str, arguments: dict) -> str:
        """根据名称执行工具。"""
        if name == "view_file":
            return self.view_file(arguments.get("path", ""))
        elif name == "get_document":
            return self.get_document(arguments.get("doc_id", ""))
        else:
            return f"错误：未知工具 '{name}'"

    # --- LLM 调用 ---

    async def _call_llm_raw(self, payload: dict) -> Tuple[int, str]:
        """原始 LLM API 调用。"""
        session = await self._get_session()
        try:
            async with session.post(
                f"{self.config.llm_base_url.rstrip('/')}/chat/completions",
                json=payload,
            ) as resp:
                body = await resp.text()
                return resp.status, body
        except Exception as e:
            logger.error(f"[SubAgent-{self.manual_name}] LLM 请求异常: {e}")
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
            return None
        return self._parse_openai_response(body)

    async def _call_llm_with_functions(self, messages: list) -> Optional[dict]:
        """使用 OpenAI functions 旧格式调用 LLM。"""
        functions = [
            {k: v for k, v in TOOL_DEFINITIONS["view_file"].items() if k != "parameters"} | {"parameters": TOOL_DEFINITIONS["view_file"]["parameters"]},
            {k: v for k, v in TOOL_DEFINITIONS["get_document"].items() if k != "parameters"} | {"parameters": TOOL_DEFINITIONS["get_document"]["parameters"]},
        ]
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
            return None
        return self._parse_openai_response(body, mode="functions")

    async def _call_llm_react(self, messages: list) -> Optional[dict]:
        """使用 ReAct 纯文本格式调用 LLM。"""
        clean_messages = self._clean_messages_for_react(messages)
        payload = {
            "model": self.config.llm_model,
            "messages": clean_messages,
            "temperature": self.config.llm_temperature,
            "max_tokens": self.config.llm_max_tokens,
        }
        status, body = await self._call_llm_raw(payload)
        if status != 200:
            return None
        return self._parse_react_response(body)

    async def _call_llm(self, messages: list, strategy: str) -> Optional[dict]:
        """使用指定策略调用 LLM。"""
        if strategy == "tools":
            result = await self._call_llm_with_tools(messages)
        elif strategy == "functions":
            result = await self._call_llm_with_functions(messages)
        else:
            result = await self._call_llm_react(messages)

        if result is None and strategy != "react":
            logger.warning(f"[SubAgent-{self.manual_name}] 策略 '{strategy}' 调用失败，降级到 react")
            if messages and messages[0].get("role") == "system":
                messages[0] = {"role": "system", "content": REACT_SYSTEM_PROMPT}
            result = await self._call_llm_react(messages)

        return result

    # --- 响应解析 ---

    def _parse_openai_response(self, body: str, mode: str = "tools") -> Optional[dict]:
        """解析 OpenAI 格式的响应。"""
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

            if mode == "tools" and message.get("tool_calls"):
                for tc in message["tool_calls"]:
                    func = tc.get("function", {})
                    try:
                        args = json.loads(func.get("arguments", "{}"))
                    except json.JSONDecodeError:
                        args = {}
                    result["tool_calls"].append({
                        "id": tc.get("id", ""),
                        "function": {"name": func.get("name", ""), "arguments": args},
                    })
            elif mode == "functions" and message.get("function_call"):
                func = message["function_call"]
                try:
                    args = json.loads(func.get("arguments", "{}"))
                except json.JSONDecodeError:
                    args = {}
                result["tool_calls"].append({
                    "id": "fc_0",
                    "function": {"name": func.get("name", ""), "arguments": args},
                })

            return result
        except (json.JSONDecodeError, KeyError, IndexError) as e:
            logger.error(f"[SubAgent-{self.manual_name}] 解析 OpenAI 响应失败: {e}")
            return None

    def _parse_react_response(self, body: str) -> Optional[dict]:
        """解析 ReAct 风格的响应。"""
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
            tool_blocks = re.findall(r"```tool\s*\n(.*?)\n```", content, re.DOTALL)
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

            # 内联工具调用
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

            # 清理内容中的工具代码块
            if result["tool_calls"]:
                cleaned = content
                cleaned = re.sub(r"```tool\s*\n.*?\n```", "", cleaned, flags=re.DOTALL)
                cleaned = re.sub(r"```json\s*\n.*?\n```", "", cleaned, flags=re.DOTALL)
                result["content"] = cleaned.strip()

            return result
        except (json.JSONDecodeError, KeyError, IndexError) as e:
            logger.error(f"[SubAgent-{self.manual_name}] 解析 ReAct 响应失败: {e}")
            return None

    # --- 消息清理 ---

    def _clean_messages_for_functions(self, messages: list) -> list:
        """为 functions 模式清理消息。"""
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
        """为 ReAct 模式清理消息。"""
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

    # --- 核心导航循环 ---

    async def navigate(self, query: str, strategy: str) -> dict:
        """在本手册的技能树内导航，回答查询。

        Args:
            query: 用户查询文本。
            strategy: 工具调用策略。

        Returns:
            包含 answer, turns, documents_retrieved, tokens 等字段的字典。
        """
        start = time.time()
        logger.info(f"[SubAgent-{self.manual_name}] 开始导航 (策略={strategy}, 匹配分数={self.match_score:.3f})")

        # 选择系统提示词
        if strategy == "react":
            system_prompt = REACT_SYSTEM_PROMPT
        else:
            system_prompt = NAVIGATION_SYSTEM_PROMPT_BASE + (
                "\n\n## 可用工具\n\n"
                "你有两个工具：**view_file(path)** 和 **get_document(doc_id)**。"
                "使用它们来导航技能层次结构并检索文档。\n"
            )

        # 构建用户消息
        user_message = (
            f"你正在《{self.manual_name}》手册中搜索信息。\n\n"
            f"请从阅读 SKILL.md 开始导航。\n\n"
            f"## 用户问题\n\n{query}"
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]

        turn = 0
        documents_retrieved = []
        total_input_tokens = 0
        total_output_tokens = 0
        current_strategy = strategy

        while turn < self.config.max_turns:
            turn += 1
            logger.info(f"[SubAgent-{self.manual_name}] 导航轮次 {turn}/{self.config.max_turns}")

            response = await self._call_llm(messages, current_strategy)
            if not response:
                if current_strategy != "react":
                    current_strategy = "react"
                    messages[0] = {"role": "system", "content": REACT_SYSTEM_PROMPT}
                    continue
                break

            assistant_content = response.get("content", "")
            total_input_tokens += response.get("input_tokens", 0)
            total_output_tokens += response.get("output_tokens", 0)
            tool_calls = response.get("tool_calls", [])
            finish_reason = response.get("finish_reason", "")

            if not tool_calls:
                messages.append({"role": "assistant", "content": assistant_content})
                break

            if finish_reason == "stop" and not tool_calls:
                messages.append({"role": "assistant", "content": assistant_content})
                break

            # 记录 assistant 消息
            if current_strategy == "tools":
                messages.append({
                    "role": "assistant",
                    "content": assistant_content or None,
                    "tool_calls": tool_calls,
                })
            elif current_strategy == "functions":
                if tool_calls:
                    tc = tool_calls[0]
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
                messages.append({"role": "assistant", "content": assistant_content})

            # 执行工具调用
            for tc in tool_calls:
                func_name = tc["function"]["name"]
                func_args = tc["function"]["arguments"]

                logger.info(f"[SubAgent-{self.manual_name}] 工具调用: {func_name}({json.dumps(func_args, ensure_ascii=False)[:100]})")

                result = self.execute_tool(func_name, func_args)

                if func_name == "get_document" and not result.startswith("错误"):
                    doc_id = func_args.get("doc_id", "")
                    documents_retrieved.append(doc_id)

                if current_strategy == "tools":
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.get("id", ""),
                        "content": result,
                    })
                elif current_strategy == "functions":
                    messages.append({
                        "role": "function",
                        "name": func_name,
                        "content": result,
                    })
                else:
                    messages.append({
                        "role": "user",
                        "content": f"[{func_name} 工具结果]\n{result}",
                    })

        answer = self._extract_answer(messages)
        elapsed = time.time() - start

        logger.info(f"[SubAgent-{self.manual_name}] 导航完成: {turn} 轮, "
                    f"{len(documents_retrieved)} 个文档, {elapsed:.1f}s")

        return {
            "manual_name": self.manual_name,
            "answer": answer,
            "turns": turn,
            "strategy": current_strategy,
            "documents_retrieved": documents_retrieved,
            "match_score": self.match_score,
            "input_tokens": total_input_tokens,
            "output_tokens": total_output_tokens,
            "elapsed": elapsed,
        }

    @staticmethod
    def _extract_answer(messages: list) -> str:
        """从消息历史中提取最终答案。"""
        for msg in reversed(messages):
            if msg.get("role") == "assistant" and msg.get("content"):
                content = msg["content"]
                content = re.sub(r"```tool\s*\n.*?\n```", "", content, flags=re.DOTALL)
                content = re.sub(r"```json\s*\n.*?\n```", "", content, flags=re.DOTALL)
                return content.strip()

        return "未能找到相关信息。"


# ── 主导航代理 ──

class NavigatorAgent:
    """LLM 代理，通过两阶段并行导航来回答查询。

    Stage 1: 按手册名关键词筛选
    Stage 2: 每个匹配手册启动独立 SubAgent 并行导航
    结果汇总: 合并各 SubAgent 结果生成综合答案
    """

    def __init__(self, config: ServeConfig):
        self.config = config
        self.skills_dir = config.skills_dir
        self.doc_store: Dict[str, dict] = {}
        self.skill_metadata: List[dict] = []
        self.manual_index: Dict[str, dict] = {}
        self.manual_matcher: Optional[ManualMatcher] = None
        self._session: Optional[aiohttp.ClientSession] = None
        self._connector: Optional[aiohttp.TCPConnector] = None
        self._detected_strategy: Optional[str] = None
        self._load_doc_store()
        self._load_skill_metadata()
        self._load_manual_index()

    def _load_doc_store(self):
        """从 documents.json 加载全局文档存储。"""
        docs_path = self.config.output_dir / "documents.json"
        if docs_path.exists():
            with open(docs_path, "r", encoding="utf-8") as f:
                self.doc_store = json.load(f)
            logger.info(f"已加载 {len(self.doc_store)} 个全局文档")
        else:
            logger.warning(f"全局文档存储未找到: {docs_path}")

    def _load_skill_metadata(self):
        """从顶层目录加载技能元数据。"""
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

    def _load_manual_index(self):
        """加载 MANUAL_INDEX.json 并初始化手册匹配器。"""
        index_path = self.config.output_dir / "MANUAL_INDEX.json"
        if index_path.exists():
            with open(index_path, "r", encoding="utf-8") as f:
                self.manual_index = json.load(f)
            self.manual_matcher = ManualMatcher(
                self.manual_index,
                threshold=self.config.manual_match_threshold,
            )
            logger.info(f"已加载手册索引: {len(self.manual_index)} 个手册")
        else:
            logger.warning(f"手册索引未找到: {index_path}，将使用传统模式")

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
            self._connector = aiohttp.TCPConnector(limit=64, force_close=True)
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=180.0),
                connector=self._connector,
                headers={
                    "Authorization": f"Bearer {self.config.llm_api_key}",
                    "Content-Type": "application/json",
                },
            )
        return self._session

    async def close(self):
        """安全关闭 session 和 connector。"""
        if self._session and not self._session.closed:
            await self._session.close()
        if self._connector and not self._connector.closed:
            await self._connector.close()

    # --- 策略检测 ---

    async def _detect_strategy(self) -> str:
        """自动检测 API 支持哪种工具调用策略。"""
        if self._detected_strategy:
            return self._detected_strategy

        strategy = self.config.tool_strategy
        if strategy != "auto":
            self._detected_strategy = strategy
            logger.info(f"使用配置的工具策略: {strategy}")
            return strategy

        logger.info("自动检测工具调用策略...")
        session = await self._get_session()
        test_messages = [
            {"role": "system", "content": "你是一个有帮助的助手。"},
            {"role": "user", "content": "你好"},
        ]

        # 尝试 tools 格式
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
                    return "tools"
        except Exception:
            pass

        # 尝试 functions 格式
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
                    return "functions"
        except Exception:
            pass

        # 默认 react
        self._detected_strategy = "react"
        logger.info("检测到策略: react（纯文本工具调用）")
        return "react"

    # --- Stage 1: 手册筛选 ---

    def _filter_manuals(self, query: str) -> List[Tuple[str, float]]:
        """Stage 1: 根据查询匹配手册。

        Returns:
            [(手册名, 匹配分数)] 列表，按分数降序。
        """
        if not self.manual_matcher:
            # 无手册索引，返回所有手册
            return [(meta.get("name", ""), 1.0) for meta in self.skill_metadata]

        matched = self.manual_matcher.match(query)

        # 限制最大导航手册数
        matched = matched[:self.config.max_manuals_to_navigate]

        if matched:
            logger.info(f"Stage 1 手册筛选: 查询匹配到 {len(matched)} 个手册:")
            for name, score in matched:
                logger.info(f"  [{name}] 匹配分数: {score:.3f}")
        else:
            logger.info("Stage 1 手册筛选: 未找到匹配手册，将搜索所有手册")
            # 未匹配时返回所有手册（降级策略）
            matched = [(name, 0.0) for name in self.manual_index.keys()]
            matched = matched[:self.config.max_manuals_to_navigate]

        return matched

    # --- SubAgent 工厂 ---

    def _create_subagent(self, manual_name: str, match_score: float) -> Optional[ManualSubAgent]:
        """为指定手册创建 SubAgent 实例。

        Args:
            manual_name: 手册名称。
            match_score: Stage 1 匹配分数。

        Returns:
            ManualSubAgent 实例，如果手册目录或文档不存在则返回 None。
        """
        # 查找手册的技能目录
        manual_info = self.manual_index.get(manual_name, {})
        skill_dir_name = manual_info.get("skill_dir", "")

        if skill_dir_name:
            skill_dir = self.skills_dir / skill_dir_name
        else:
            # 尝试从 skill_metadata 中查找
            for meta in self.skill_metadata:
                if meta.get("manual_name") == manual_name or meta.get("name") == manual_name:
                    skill_dir = self.skills_dir / meta.get("path", "")
                    break
            else:
                # 模糊匹配
                skill_dir = None
                for d in self.skills_dir.iterdir():
                    if d.is_dir() and manual_name in d.name:
                        skill_dir = d
                        break

        if skill_dir is None or not skill_dir.exists():
            logger.warning(f"[SubAgent] 手册 [{manual_name}] 的技能目录未找到")
            return None

        # 加载手册专属的文档存储
        manual_doc_store: Dict[str, dict] = {}
        manual_docs_path = skill_dir / "documents.json"
        if manual_docs_path.exists():
            with open(manual_docs_path, "r", encoding="utf-8") as f:
                manual_doc_store = json.load(f)
            logger.info(f"[SubAgent] 手册 [{manual_name}] 加载了 {len(manual_doc_store)} 个文档")
        else:
            # 从全局文档存储中筛选
            manual_doc_ids = set(manual_info.get("doc_ids", []))
            if manual_doc_ids:
                for doc_id in manual_doc_ids:
                    if doc_id in self.doc_store:
                        manual_doc_store[doc_id] = self.doc_store[doc_id]
            logger.info(f"[SubAgent] 手册 [{manual_name}] 从全局存储中加载了 {len(manual_doc_store)} 个文档")

        if not manual_doc_store:
            logger.warning(f"[SubAgent] 手册 [{manual_name}] 没有可用的文档存储")
            return None

        return ManualSubAgent(
            manual_name=manual_name,
            skill_dir=skill_dir,
            doc_store=manual_doc_store,
            match_score=match_score,
            config=self.config,
        )

    # --- 结果汇总 ---

    async def _aggregate_results(
        self, query: str, subagent_results: List[dict]
    ) -> str:
        """汇总多个 SubAgent 的导航结果生成综合答案。

        Args:
            query: 原始用户查询。
            subagent_results: 各 SubAgent 的结果列表。

        Returns:
            综合答案文本。
        """
        if not subagent_results:
            return "未找到相关信息。"

        # 只有单个结果，直接返回
        if len(subagent_results) == 1:
            return subagent_results[0]["answer"]

        strategy = self.config.aggregation_strategy

        if strategy == "best":
            # 选择匹配分数最高手册的答案
            best = max(subagent_results, key=lambda r: r.get("match_score", 0))
            return best["answer"]

        elif strategy == "concat":
            # 简单拼接
            parts = []
            for r in subagent_results:
                if r["answer"] and r["answer"] != "未能找到相关信息。":
                    parts.append(f"**《{r['manual_name']}》**:\n{r['answer']}")
            if not parts:
                return "未找到相关信息。"
            return "\n\n---\n\n".join(parts)

        else:  # "llm_merge" - 默认策略
            # 构建 LLM 汇总提示
            agent_results_parts = []
            for r in subagent_results:
                answer = r["answer"]
                if answer and answer != "未能找到相关信息。":
                    docs_info = ""
                    if r.get("documents_retrieved"):
                        docs_info = f"（检索到 {len(r['documents_retrieved'])} 个文档: {', '.join(r['documents_retrieved'][:5])}）"
                    agent_results_parts.append(
                        f"### 手册: 《{r['manual_name']}》（匹配分数: {r.get('match_score', 0):.3f}）{docs_info}\n\n{answer}"
                    )

            if not agent_results_parts:
                return "未找到相关信息。"

            agent_results_text = "\n\n".join(agent_results_parts)
            prompt = AGGREGATION_PROMPT.format(
                query=query,
                agent_results=agent_results_text,
            )

            # 调用 LLM 生成汇总答案
            try:
                session = await self._get_session()
                payload = {
                    "model": self.config.llm_model,
                    "messages": [
                        {"role": "system", "content": "你是一个知识汇总代理，擅长综合多个来源的信息。"},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.3,
                    "max_tokens": self.config.llm_max_tokens,
                }
                async with session.post(
                    f"{self.config.llm_base_url.rstrip('/')}/chat/completions",
                    json=payload,
                ) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        merged = data["choices"][0]["message"]["content"].strip()
                        logger.info(f"结果汇总: LLM 合并 {len(subagent_results)} 个 SubAgent 答案")
                        return merged
                    else:
                        text = await resp.text()
                        logger.warning(f"汇总 LLM 调用失败 ({resp.status}): {text[:200]}")
                        # 降级到 concat
                        parts = []
                        for r in subagent_results:
                            if r["answer"] and r["answer"] != "未能找到相关信息。":
                                parts.append(f"**《{r['manual_name']}》**:\n{r['answer']}")
                        return "\n\n---\n\n".join(parts) if parts else "未找到相关信息。"
            except Exception as e:
                logger.error(f"汇总 LLM 调用异常: {e}")
                # 降级到 concat
                parts = []
                for r in subagent_results:
                    if r["answer"] and r["answer"] != "未能找到相关信息。":
                        parts.append(f"**《{r['manual_name']}》**:\n{r['answer']}")
                return "\n\n---\n\n".join(parts) if parts else "未找到相关信息。"

    # --- 主入口 ---

    async def answer_query(self, query: str) -> dict:
        """通过两阶段并行导航回答查询。

        Stage 1: 按手册名关键词筛选
        Stage 2: 每个匹配手册启动独立 SubAgent 并行导航
        结果汇总: 合并各 SubAgent 结果生成综合答案
        """
        start = time.time()

        strategy = await self._detect_strategy()

        # ── Stage 1: 手册筛选 ──
        matched_manuals = self._filter_manuals(query) if self.config.manual_keyword_match else []

        if not matched_manuals and self.manual_index:
            # 如果没有匹配且存在手册索引，使用所有手册
            matched_manuals = [(name, 0.0) for name in self.manual_index.keys()]
            matched_manuals = matched_manuals[:self.config.max_manuals_to_navigate]

        if not matched_manuals and self.skill_metadata:
            # 降级：使用所有技能元数据
            matched_manuals = [(meta.get("name", ""), 0.0) for meta in self.skill_metadata]

        logger.info(f"Stage 1 完成: 匹配到 {len(matched_manuals)} 个手册")

        # ── Stage 2: 并行 SubAgent 导航 ──
        if self.config.subagent_parallel and len(matched_manuals) > 0:
            subagent_results = await self._run_subagents_parallel(
                query, matched_manuals, strategy
            )
        else:
            # 降级到单一 Agent 串行模式（向后兼容）
            subagent_results = await self._run_single_agent(
                query, matched_manuals, strategy
            )

        # ── 结果汇总 ──
        aggregated_answer = await self._aggregate_results(query, subagent_results)

        elapsed = time.time() - start

        # 汇总统计
        all_documents = []
        total_input_tokens = 0
        total_output_tokens = 0
        for r in subagent_results:
            all_documents.extend(r.get("documents_retrieved", []))
            total_input_tokens += r.get("input_tokens", 0)
            total_output_tokens += r.get("output_tokens", 0)

        # 去重文档
        unique_documents = list(dict.fromkeys(all_documents))

        return {
            "answer": aggregated_answer,
            "strategy": strategy,
            "subagent_results": subagent_results,
            "num_subagents": len(subagent_results),
            "documents_retrieved": unique_documents[:self.config.max_documents],
            "matched_manuals": [name for name, score in matched_manuals],
            "input_tokens": total_input_tokens,
            "output_tokens": total_output_tokens,
            "elapsed": elapsed,
        }

    async def _run_subagents_parallel(
        self,
        query: str,
        matched_manuals: List[Tuple[str, float]],
        strategy: str,
    ) -> List[dict]:
        """为每个匹配手册创建 SubAgent 并行运行。

        Args:
            query: 用户查询。
            matched_manuals: [(手册名, 匹配分数)] 列表。
            strategy: 工具调用策略。

        Returns:
            各 SubAgent 的结果列表。
        """
        # 创建 SubAgent 实例
        subagents = []
        for manual_name, match_score in matched_manuals:
            subagent = self._create_subagent(manual_name, match_score)
            if subagent is not None:
                subagents.append(subagent)

        if not subagents:
            logger.warning("未能创建任何 SubAgent，降级到全局导航")
            return await self._run_single_agent(query, matched_manuals, strategy)

        logger.info(f"Stage 2: 启动 {len(subagents)} 个 SubAgent 并行导航")

        # 并行运行所有 SubAgent
        async def _safe_navigate(subagent: ManualSubAgent) -> dict:
            """带异常保护的导航函数。"""
            try:
                result = await subagent.navigate(query, strategy)
                return result
            except Exception as e:
                logger.error(f"[SubAgent-{subagent.manual_name}] 导航异常: {e}")
                return {
                    "manual_name": subagent.manual_name,
                    "answer": f"导航出错: {str(e)}",
                    "turns": 0,
                    "strategy": strategy,
                    "documents_retrieved": [],
                    "match_score": subagent.match_score,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "elapsed": 0,
                }
            finally:
                await subagent.close()

        # 使用 asyncio.gather 并行执行
        results = await asyncio.gather(
            *[_safe_navigate(sa) for sa in subagents],
            return_exceptions=False,
        )

        # 过滤掉异常结果
        valid_results = []
        for r in results:
            if isinstance(r, Exception):
                logger.error(f"SubAgent 执行异常: {r}")
                continue
            valid_results.append(r)

        logger.info(f"Stage 2 完成: {len(valid_results)}/{len(subagents)} 个 SubAgent 成功返回")

        return valid_results

    async def _run_single_agent(
        self,
        query: str,
        matched_manuals: List[Tuple[str, float]],
        strategy: str,
    ) -> List[dict]:
        """降级模式：单一 Agent 串行浏览所有匹配手册。

        用于向后兼容或只有一个手册的情况。
        """
        logger.info("使用单一 Agent 串行导航模式")

        # 构建技能概览（仅包含匹配的手册）
        skill_overview = self._build_skill_overview(matched_manuals)

        # 选择系统提示词
        if strategy == "react":
            system_prompt = REACT_SYSTEM_PROMPT
        else:
            system_prompt = NAVIGATION_SYSTEM_PROMPT_BASE + (
                "\n\n## 可用工具\n\n"
                "你有两个工具：**view_file(path)** 和 **get_document(doc_id)**。"
                "使用它们来导航技能层次结构并检索文档。\n"
            )

        # 添加手册筛选结果到提示
        manual_hint = ""
        if matched_manuals:
            manual_names = [name for name, score in matched_manuals]
            manual_hint = f"\n\n**Stage 1 筛选结果**：根据你的问题关键词，以下手册可能包含答案：{', '.join(manual_names)}。请优先浏览这些手册的 SKILL.md 文件。"
        elif self.manual_index:
            manual_hint = "\n\n**注意**：你的问题关键词未匹配到特定手册，将搜索所有手册。"

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"## 可用技能\n\n{skill_overview}{manual_hint}\n\n## 用户问题\n\n{query}"},
        ]

        # 导航循环
        turn = 0
        documents_retrieved = []
        total_input_tokens = 0
        total_output_tokens = 0
        current_strategy = strategy

        while turn < self.config.max_turns:
            turn += 1
            logger.info(f"导航轮次 {turn}/{self.config.max_turns} [策略={current_strategy}]")

            # 调用 LLM
            session = await self._get_session()
            if current_strategy == "tools":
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
            elif current_strategy == "functions":
                functions = [
                    {k: v for k, v in TOOL_DEFINITIONS["view_file"].items() if k != "parameters"} | {"parameters": TOOL_DEFINITIONS["view_file"]["parameters"]},
                    {k: v for k, v in TOOL_DEFINITIONS["get_document"].items() if k != "parameters"} | {"parameters": TOOL_DEFINITIONS["get_document"]["parameters"]},
                ]
                payload = {
                    "model": self.config.llm_model,
                    "messages": self._clean_messages_for_functions(messages),
                    "functions": functions,
                    "temperature": self.config.llm_temperature,
                    "max_tokens": self.config.llm_max_tokens,
                }
            else:
                payload = {
                    "model": self.config.llm_model,
                    "messages": self._clean_messages_for_react(messages),
                    "temperature": self.config.llm_temperature,
                    "max_tokens": self.config.llm_max_tokens,
                }

            try:
                async with session.post(
                    f"{self.config.llm_base_url.rstrip('/')}/chat/completions",
                    json=payload,
                ) as resp:
                    if resp.status != 200:
                        text = await resp.text()
                        logger.error(f"LLM API 错误 {resp.status}: {text[:200]}")
                        if current_strategy != "react":
                            current_strategy = "react"
                            messages[0] = {"role": "system", "content": REACT_SYSTEM_PROMPT}
                            continue
                        break
                    body = await resp.text()
            except Exception as e:
                logger.error(f"LLM 请求异常: {e}")
                break

            # 解析响应
            if current_strategy == "react":
                response = self._parse_react_response(body)
            else:
                response = self._parse_openai_response(body, mode=current_strategy)

            if not response:
                if current_strategy != "react":
                    current_strategy = "react"
                    messages[0] = {"role": "system", "content": REACT_SYSTEM_PROMPT}
                    continue
                break

            assistant_content = response.get("content", "")
            total_input_tokens += response.get("input_tokens", 0)
            total_output_tokens += response.get("output_tokens", 0)
            tool_calls = response.get("tool_calls", [])
            finish_reason = response.get("finish_reason", "")

            if not tool_calls:
                messages.append({"role": "assistant", "content": assistant_content})
                break

            if finish_reason == "stop" and not tool_calls:
                messages.append({"role": "assistant", "content": assistant_content})
                break

            # 记录带工具调用的 assistant 消息
            if current_strategy == "tools":
                messages.append({
                    "role": "assistant",
                    "content": assistant_content or None,
                    "tool_calls": tool_calls,
                })
            elif current_strategy == "functions":
                if tool_calls:
                    tc = tool_calls[0]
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
                messages.append({"role": "assistant", "content": assistant_content})

            # 执行工具调用
            for tc in tool_calls:
                func_name = tc["function"]["name"]
                func_args = tc["function"]["arguments"]

                logger.info(f"  工具调用: {func_name}({json.dumps(func_args, ensure_ascii=False)[:100]})")

                # 使用全局工具实现
                result = self._execute_global_tool(func_name, func_args)

                if func_name == "get_document" and not result.startswith("错误"):
                    doc_id = func_args.get("doc_id", "")
                    documents_retrieved.append(doc_id)

                if current_strategy == "tools":
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.get("id", ""),
                        "content": result,
                    })
                elif current_strategy == "functions":
                    messages.append({
                        "role": "function",
                        "name": func_name,
                        "content": result,
                    })
                else:
                    messages.append({
                        "role": "user",
                        "content": f"[{func_name} 工具结果]\n{result}",
                    })

        answer = self._extract_answer(messages)

        return [{
            "manual_name": matched_manuals[0][0] if matched_manuals else "全局",
            "answer": answer,
            "turns": turn,
            "strategy": current_strategy,
            "documents_retrieved": documents_retrieved,
            "match_score": matched_manuals[0][1] if matched_manuals else 0.0,
            "input_tokens": total_input_tokens,
            "output_tokens": total_output_tokens,
            "elapsed": time.time() - start if 'start' in dir() else 0,
        }]

    # --- 全局工具实现（用于降级的单一 Agent 模式）---

    def _execute_global_tool(self, name: str, arguments: dict) -> str:
        """执行全局工具调用。"""
        if name == "view_file":
            path = arguments.get("path", "")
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

        elif name == "get_document":
            doc_id = arguments.get("doc_id", "")
            doc = self.doc_store.get(doc_id)
            if not doc:
                for key, value in self.doc_store.items():
                    if key.startswith(doc_id):
                        doc = value
                        break

            if not doc:
                return f"错误：文档未找到: {doc_id}"

            manual_info = f"\n所属手册: {doc.get('manual_name', '未知')}" if doc.get('manual_name') else ""
            return f"文档 ID: {doc['doc_id']}\n标题: {doc['title']}{manual_info}\n\n{doc['content']}"
        else:
            return f"错误：未知工具 '{name}'"

    # --- 辅助方法 ---

    def _build_skill_overview(
        self, matched_manuals: Optional[List[Tuple[str, float]]] = None
    ) -> str:
        """为代理构建可用技能的概览。"""
        matched_names = set(name for name, _ in (matched_manuals or []))

        lines = ["以下技能（手册）可供导航：\n"]
        for i, meta in enumerate(self.skill_metadata):
            name = meta.get("name", f"手册-{i+1}")
            desc = meta.get("description", "无描述")
            n_docs = meta.get("num_documents", "?")
            path = meta.get("path", "")
            manual_name = meta.get("manual_name", "")

            # 如果有匹配结果，仅展示匹配的手册
            if matched_names and manual_name not in matched_names and name not in matched_names:
                continue

            match_indicator = " [已匹配]" if manual_name in matched_names or name in matched_names else ""
            lines.append(f"{i+1}. **{name}** ({n_docs} 个文档){match_indicator} - {desc}")
            lines.append(f"   路径: `{path}/SKILL.md`")

        if not any(f"[已匹配]" in line for line in lines):
            lines.append("\n从阅读 SKILL.md 文件开始探索手册的子分组。")
        else:
            lines.append("\n请优先浏览标记为 [已匹配] 的手册。")

        return "\n".join(lines)

    # --- 响应解析（降级模式用）---

    def _parse_openai_response(self, body: str, mode: str = "tools") -> Optional[dict]:
        """解析 OpenAI 格式的响应。"""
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

            if mode == "tools" and message.get("tool_calls"):
                for tc in message["tool_calls"]:
                    func = tc.get("function", {})
                    try:
                        args = json.loads(func.get("arguments", "{}"))
                    except json.JSONDecodeError:
                        args = {}
                    result["tool_calls"].append({
                        "id": tc.get("id", ""),
                        "function": {"name": func.get("name", ""), "arguments": args},
                    })
            elif mode == "functions" and message.get("function_call"):
                func = message["function_call"]
                try:
                    args = json.loads(func.get("arguments", "{}"))
                except json.JSONDecodeError:
                    args = {}
                result["tool_calls"].append({
                    "id": "fc_0",
                    "function": {"name": func.get("name", ""), "arguments": args},
                })

            return result
        except (json.JSONDecodeError, KeyError, IndexError) as e:
            logger.error(f"解析 OpenAI 响应失败: {e}")
            return None

    def _parse_react_response(self, body: str) -> Optional[dict]:
        """解析 ReAct 风格的响应。"""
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

            tool_blocks = re.findall(r"```tool\s*\n(.*?)\n```", content, re.DOTALL)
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

            if result["tool_calls"]:
                cleaned = content
                cleaned = re.sub(r"```tool\s*\n.*?\n```", "", cleaned, flags=re.DOTALL)
                cleaned = re.sub(r"```json\s*\n.*?\n```", "", cleaned, flags=re.DOTALL)
                result["content"] = cleaned.strip()

            return result
        except (json.JSONDecodeError, KeyError, IndexError) as e:
            logger.error(f"解析 ReAct 响应失败: {e}")
            return None

    def _clean_messages_for_functions(self, messages: list) -> list:
        """为 functions 模式清理消息。"""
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
        """为 ReAct 模式清理消息。"""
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

    @staticmethod
    def _extract_answer(messages: list) -> str:
        """从消息历史中提取最终答案。"""
        for msg in reversed(messages):
            if msg.get("role") == "assistant" and msg.get("content"):
                content = msg["content"]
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
