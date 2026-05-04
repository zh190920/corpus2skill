# Corpus2Skill - Don't Retrieve, Navigate!

> 基于 [arXiv:2604.14572](https://arxiv.org/abs/2604.14572) "Don't Retrieve, Navigate: Distilling Enterprise Knowledge into Navigable Agent Skills for QA and RAG" 论文的 Python 实现。

将任意文档语料库蒸馏为可导航的技能层级树（Skill Hierarchy），LLM Agent 在查询时直接**浏览**层级，而非检索。

## 核心思想

传统 RAG 把 LLM 当作检索结果的被动消费者——它只能看到 Top-k 片段，既不了解语料库全貌，也不知道自己错过了什么。Corpus2Skill 的核心洞察：**与其让模型搜索层级，不如让模型直接浏览层级。**

### 架构：离线编译 + 在线导航

**编译阶段（Offline Compile）**：
1. 加载文档 → TF-IDF/Sentence-Transformer 嵌入
2. 迭代 K-Means 自底向上聚类，构建多层级主题树
3. LLM 生成路由式摘要（主题范围、回答问题类型、关键术语）
4. 物化为文件系统：根节点 SKILL.md → 子节点 INDEX.md → 叶节点文档ID

**服务阶段（Online Navigate）**：
- Agent 拥有两个工具：`view_file(path)` 浏览层级文件 + `get_document(doc_id)` 获取全文
- 渐进式披露：Agent 启动时只看到技能名和描述，选中后才加载完整内容
- 支持定向回溯和跨分支综合

## 项目结构

```
corpus2skill/
├── __init__.py           # 包入口
├── __main__.py           # CLI 入口 (python -m corpus2skill)
├── config.py             # CompileConfig & ServeConfig 配置
├── loader.py             # 文档加载 (.txt/.md/.json/.jsonl)
├── embedder.py           # 嵌入后端 (TF-IDF + SVD / Sentence-Transformer)
├── clustering.py         # 迭代 K-Means 层级聚类
├── summarizer.py         # 异步 LLM 摘要和标签生成
├── skill_builder.py      # 构建 SKILL.md / INDEX.md / documents.json
├── navigator.py          # 服务期导航 Agent (工具调用 + 多轮对话)
scripts/
├── demo.py               # 完整演示（需 LLM 服务）
├── demo_no_llm.py        # 离线演示（无需 LLM，验证编译流程）
├── generate_test_corpus.py # 生成大型测试语料库
test_corpus/              # 小型测试文档（10篇，模拟 Wix 知识库）
test_corpus_large/        # 大型测试文档（51篇，9个主题）
setup.py                  # 安装配置
```

## 快速开始

### 1. 安装依赖

```bash
cd corpus2skill
pip install numpy scikit-learn scipy aiohttp pyyaml rich click
```

可选（使用 Sentence-Transformer 嵌入）：
```bash
pip install sentence-transformers torch
```

### 2. 启动 LLM 服务（用于摘要和导航）

Corpus2Skill 使用 OpenAI 兼容 API，支持：
- **Ollama**（推荐本地运行）：`ollama serve` 然后拉取模型 `ollama pull qwen2.5:7b`
- **vLLM / LM Studio**：任何 OpenAI 兼容端点
- **OpenAI API**：设置 `--llm-url https://api.openai.com/v1 --llm-key sk-xxx`

### 3. 编译语料库

```bash
# 使用 TF-IDF 嵌入（无需 GPU）
python -m corpus2skill compile \
    --input ./test_corpus_large \
    --output ./my_output \
    --p 5 --max-top 6 \
    --embed-backend tfidf

# 使用 Sentence-Transformer 嵌入（需 torch + GPU）
python -m corpus2skill compile \
    --input ./test_corpus_large \
    --output ./my_output \
    --p 10 --max-top 8 \
    --embed-backend sentence \
    --embed-model all-MiniLM-L6-v2
```

### 4. 查询

```bash
# 单次查询
python -m corpus2skill query \
    --output ./my_output \
    --query "How do I switch my business from sole proprietorship to LLC?"

# 交互模式
python -m corpus2skill query \
    --output ./my_output \
    --interactive
```

### 5. 编程接口

```python
import asyncio
from corpus2skill.config import CompileConfig, ServeConfig
from corpus2skill.compile import compile_corpus
from corpus2skill.navigator import NavigatorAgent

async def main():
    # 编译
    config = CompileConfig(
        input_dir="./test_corpus_large",
        output_dir="./my_output",
        branching_ratio=5,
        max_top_clusters=6,
        embed_backend="tfidf",
        llm_base_url="http://localhost:11434/v1",
        llm_model="qwen2.5:7b",
    )
    await compile_corpus(config)

    # 查询
    serve_config = ServeConfig(
        skills_dir="./my_output/skills",
        output_dir="./my_output",
        llm_base_url="http://localhost:11434/v1",
        llm_model="qwen2.5:7b",
    )
    agent = NavigatorAgent(serve_config)
    result = await agent.answer_query("How do I change the currency for my course?")
    print(result["answer"])
    await agent.close()

asyncio.run(main())
```

## 离线测试（无需 LLM）

```bash
# 小型测试（10篇文档）
python scripts/demo_no_llm.py

# 生成大型测试语料并运行
python scripts/generate_test_corpus.py
# 然后手动测试编译流程
```

## 编译参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--p` | 10 | 分支比率（每个聚类节点的子节点数） |
| `--max-top` | 8 | 最大顶层技能数（K） |
| `--min-size` | 3 | 最小聚类大小（小于此值合并到最近邻） |
| `--max-chars` | 8000 | 每篇文档最大字符数 |
| `--embed-backend` | tfidf | 嵌入后端：tfidf（本地无需GPU）或 sentence（需torch） |
| `--embed-dim` | 256 | TF-IDF+SVD 输出维度 |
| `--llm-model` | qwen2.5:7b | LLM 模型名称 |
| `--llm-concurrent` | 16 | 最大并发 LLM 调用数 |

## 工具调用策略（兼容性）

导航 Agent 支持三种工具调用格式，**自动降级检测**，兼容各种 LLM API：

| 策略 | 说明 | 适用 API |
|------|------|----------|
| `tools` | OpenAI tools 标准格式 | OpenAI, Claude, 部分 Ollama 模型 |
| `functions` | OpenAI functions 旧格式 | 通义千问、智谱GLM、部分国产 API |
| `react` | ReAct 纯文本格式（通用） | **任何 LLM 均可**，无工具调用依赖 |

默认 `--tool-strategy auto` 会自动检测 API 支持的格式（按 tools → functions → react 顺序尝试）。

```bash
# 自动检测（推荐）
python -m corpus2skill query --output ./my_output --query "如何修改货币？"

# 强制使用 ReAct（适用于任何 LLM）
python -m corpus2skill query --output ./my_output --query "如何修改货币？" --tool-strategy react

# 如果遇到 "Input should be 'function'" 报错，直接用：
python -m corpus2skill query --output ./my_output --query "如何修改货币？" --tool-strategy react
```

**ReAct 模式原理**：在 system prompt 中描述工具格式，LLM 输出 `\`\`\`tool\n{"name": "view_file", "arguments": {...}}\n\`\`` 代码块，程序解析并执行，结果以文本形式回传。这种方式不需要 API 原生支持 function calling，因此兼容所有 LLM。

## 异步并发设计

整个系统基于 Python asyncio 构建，支持高并发：

- **嵌入阶段**：批处理向量化（TF-IDF 或 Sentence-Transformer）
- **聚类阶段**：NumPy 向量化运算 + sklearn K-Means
- **LLM 摘要**：异步信号量控制并发（默认16路并发）
- **导航查询**：异步 HTTP 客户端调用 LLM API，三种工具调用策略自动降级

## 导航复杂度

层级深度为 O(log_p N)：
- N=6,221 篇文档，p=10 → L=3 层，约30个摘要即可定位目标
- N=100,000 篇文档，p=10 → L=5 层

Agent 每步读取一个导航文件（约 1-2KB），逐步缩小候选范围：
N → ÷p → N/p → ÷p → N/p² → ... → 1

## 输出文件格式

### SKILL.md（根级别）
```yaml
---
name: skill-01-wix-commerce-monetization
description: Full Wix commerce and monetization ecosystem...
level: 3
num_documents: 1513
---
## Contents
### Sub-groups (directories)
- `group-00-wix-restaurants/` (159 docs): Wix Restaurants orders, menus...
- `group-01-wix-payments-ecosystem/` (87): Payment processing, account mgmt...
```

### INDEX.md（叶级别）
```yaml
---
name: L1-C298
description: Fraud prevention and payment security within Wix Payments.
level: 1
num_documents: 5
---
### Documents (5 items)
- `56ae76`: Best Practices for Accepting Card Payments
- `448d79`: About the 'Liability Shift'
- `bb73d9`: Declined Payment Due to Suspected Fraud
```

## Latest Updates

- 2026-05-04 根据文件名关键词进行手册粗过滤，每个手册含有一个subagent执行内部的检索
- 2026-05-03 实现基本异步两阶段功能

## 引用

```bibtex
@misc{sun2026dontretrievenavigatedistilling,
    title={Don't Retrieve, Navigate: Distilling Enterprise Knowledge into Navigable Agent Skills for QA and RAG},
    author={Yiqun Sun and Pengfei Wei and Lawrence B. Hsieh},
    year={2026},
    eprint={2604.14572},
    archivePrefix={arXiv},
    primaryClass={cs.IR},
}
```
