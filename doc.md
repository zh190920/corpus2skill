## 一、项目总体架构

Corpus2Skill 采用**两阶段架构**（论文核心设计）：

```
┌─────────────────────────────────────────────────────────┐
│                 离线编译阶段 (Compile)                     │
│  文档 → 嵌入 → 迭代K-Means聚类 → LLM摘要/标签 → 技能树文件  │
└────────────────────────┬────────────────────────────────┘
                         │ 输出: skills/ + documents.json
┌────────────────────────▼────────────────────────────────┐
│                 在线导航阶段 (Serve)                      │
│  用户查询 → Agent浏览SKILL.md → 钻入INDEX.md → get_document│
│         → 定向回溯 / 跨分支综合 → 生成回答                   │
└─────────────────────────────────────────────────────────┘
```

---

## 二、各模块详解

### 1. `config.py` — 配置中心

**作用**：定义编译阶段和服务阶段的所有可配置参数，使用 Python `dataclass` 实现。

**实现原理**：
- `CompileConfig`：编译阶段配置，包含：
  - `branching_ratio (p)`：分支比率，即每个聚类节点目标包含的子节点数。论文默认 p=10，意味着 Agent 每步阅读一个导航文件后，从中选择约10个分支之一
  - `max_top_clusters (K)`：最大顶层技能数，控制最终生成几棵技能树。论文 WixQA 用 K=7
  - `min_cluster_size`：最小聚类大小，小于此值的聚类会被合并到最近邻，防止产生孤立的"碎片"节点
  - `embed_backend`：嵌入后端选择，`"tfidf"` 纯本地无需GPU，`"sentence"` 需要 torch+GPU
  - `llm_max_concurrent`：LLM 并发调用上限，用 asyncio.Semaphore 控制，防止 API 过载

- `ServeConfig`：服务阶段配置，包含导航 Agent 的 LLM 参数、最大轮次等

- `__post_init__` 钩子：自动将路径字符串转为 Path 对象，并从环境变量 `LLM_API_KEY` 读取 API Key

**设计考量**：两个阶段的配置完全解耦，因为编译阶段侧重批处理吞吐量（高并发摘要），服务阶段侧重交互式延迟（低延迟导航）。

---

### 2. `loader.py` — 文档加载器

**作用**：从目录中读取各种格式的文档，统一转换为 `Document` 对象，并生成 content-hash ID。

**实现原理**：

```
文件系统 (.txt/.md/.json/.jsonl)
        │
        ▼
   格式分发器 (_LOADERS 字典)
        │
   ┌────┼────┐
   │    │    │
  .txt .json .jsonl
   │    │    │
   ▼    ▼    ▼
 _load_txt/_load_json/_load_jsonl
        │
        ▼
   Document(doc_id, title, content, source, metadata)
```

**关键实现细节**：

- **Content-hash ID**：使用 `SHA-256(content)[:12]` 取前12个十六进制字符作为文档ID。这是论文中的核心设计——"content-hash-based unique identifier, ensuring deterministic, collision-free IDs that are independent of the source system's naming scheme"。好处是：同一内容无论从哪个文件加载，ID恒定不变，保证去重和引用的一致性

- **多格式支持**：
  - `.txt/.md`：整个文件作为一个文档，文件名作为标题
  - `.json`：支持单个对象或数组，识别 `contents`/`content`/`text` 字段
  - `.jsonl`：每行一个 JSON 对象，逐行解析

- **去重机制**：通过 `seen_ids` 集合跳过重复 doc_id，确保相同内容的文档不会重复进入语料库

- **截断保护**：`max_chars` 参数控制单文档最大长度，超长文档截断并追加 `[...truncated]` 标记

---

### 3. `embedder.py` — 嵌入后端

**作用**：将文本转换为稠密向量表示，为后续的 K-Means 聚类提供特征输入。

**实现原理**：

提供两个后端，通过工厂函数 `create_embed_backend()` 选择：

#### TF-IDF + TruncatedSVD 后端（默认，无需GPU）

```
原始文本
   │
   ▼ TfidfVectorizer
 稀疏 TF-IDF 矩阵 (n_docs × vocab_size)
   │
   ▼ TruncatedSVD
 稠密低维矩阵 (n_docs × dim)
   │
   ▼ L2 归一化
 单位向量 (用于余弦相似度等价于点积)
```

- **TfidfVectorizer** 配置：`sublinear_tf=True`（使用 1+log(tf) 替代原始词频，抑制高频词影响），`max_df=0.95`（去除出现在95%以上文档中的词），`min_df=2`（去除只出现在1个文档中的词）
- **TruncatedSVD**：将高维稀疏矩阵投影到低维稠密空间，dim 默认256。首次调用时 `fit_transform`，后续 `transform`
- **L2 归一化**：让每个向量长度为1，这样后续 K-Means 中 L2 距离等价于余弦距离

#### Sentence-Transformer 后端（需 torch+GPU）

- 使用 `sentence-transformers` 库，加载预训练模型（默认 `all-MiniLM-L6-v2`）
- `model.encode()` 批量编码，自动批处理
- 同样做 L2 归一化

**为什么两种后端？** TF-IDF 后端让项目无需安装 PyTorch 即可运行，降低门槛；Sentence-Transformer 提供更好的语义嵌入质量，适合大规模语料。

---

### 4. `clustering.py` — 迭代层级聚类

**作用**：实现论文的核心算法——迭代 K-Means 自底向上聚类，构建多层级主题树。

**实现原理**：

```
Step 1: 对 N 个文档嵌入做 K-Means → ⌈N/p⌉ 个叶聚类
Step 2: 对叶聚类嵌入做 K-Means → 更少的上层聚类
Step 3: 重复 Step 2 直到聚类数 ≤ K
Step 4: 合并过小的聚类到最近邻
Step 5: 自底向上分配层级编号
```

这是论文 3.2 节 "Iterative hierarchical clustering" 的直接实现：

**关键数据结构 — `ClusterNode`**：
```python
@dataclass
class ClusterNode:
    node_id: str           # 唯一标识
    label: str             # LLM 生成的文件系统安全标签
    summary: str           # LLM 生成的路由式摘要
    level: int             # 层级（1=叶，越往上越大）
    doc_ids: List[str]     # 叶节点的文档ID列表
    children: List[ClusterNode]  # 子节点
    embedding: np.ndarray  # 该聚类的向量表示
    parent: ClusterNode    # 父节点引用
```

**迭代聚类的核心逻辑** (`_iterative_cluster`)：

1. **Level 0**：对全部文档嵌入做 K-Means，分为 `ceil(N/p)` 组。每个组的嵌入取组内均值并 L2 归一化作为该组的"代表向量"

2. **Level 1+**：将当前层的聚类嵌入作为输入，再做 K-Means，产生更少的上层聚类。**关键**：这里不是对摘要文本重新嵌入（论文中是用 LLM 摘要重新嵌入），而是直接用聚类质心嵌入，因为我们的摘要可能还没生成

3. **终止条件**：当聚类数量 ≤ K 时停止，K 个根节点就是最终的技能树

**小聚类合并** (`_merge_small_clusters`)：

遍历所有节点，如果某个节点的文档数 < `min_cluster_size`，就计算其嵌入与所有其他节点的余弦相似度，合并到最相似的节点中。这避免了产生只有1-2篇文档的孤立"碎片"技能。

**层级编号** (`_assign_levels`)：

自底向上递归：叶节点 level=1，父节点 level=max(子节点level)+1。这确保了根节点的 level 最大，与论文中的描述一致。

**复杂度分析**（与论文一致）：
- 深度 L = ⌈log_p(N)⌉
- 对于 N=6,221, p=10 → L=3
- Agent 最多读取 L 个导航文件即可定位目标文档

---

### 5. `summarizer.py` — 异步 LLM 摘要器

**作用**：使用 LLM 为每个文档和聚类节点生成路由式摘要和文件系统安全标签。

**实现原理**：

#### AsyncLLMClient — 异步 LLM 客户端

```
                    ┌─── Semaphore(16) ───┐
                    │  并发控制，最多16路    │
  generate(prompt) ─┤                     ├─→ aiohttp POST → OpenAI兼容API
                    │  重试3次，指数退避    │
                    └─────────────────────┘
```

- **OpenAI 兼容 API**：支持 Ollama、vLLM、LM Studio 等任何兼容端点
- **asyncio.Semaphore**：控制最大并发数，防止 API 过载或超限
- **重试机制**：429（速率限制）和连接错误时指数退避重试，最多3次
- **aiohttp.ClientSession**：复用 HTTP 连接，减少 TCP 握手开销

#### ClusterSummarizer — 两阶段摘要生成

论文中的摘要分两级：

**阶段1：文档级摘要** (`summarize_documents`)
```
每篇文档 → LLM → 2-3句摘要（主题、回答的问题类型、关键术语）
```
- 使用 `DOC_SUMMARY_PROMPT` 模板，截断文档内容到前3000字符以节省 token
- 批量并发调用，每批32个

**阶段2：聚类级摘要+标签** (`summarize_clusters`)
```
自底向上，逐层处理：
  叶聚类 → 读取子文档摘要 → LLM → 聚类摘要 + 标签
  中间聚类 → 读取子聚类摘要 → LLM → 更高层摘要 + 标签
```
- 先收集所有节点按 level 排序（自底向上）
- 每层内部批量并发生成摘要和标签
- 标签经过 `_sanitize_label` 处理：转小写、空格变连字符、去除特殊字符、限制50字符

**路由式摘要设计**：摘要不是简单的"该聚类讲了什么"，而是包含三要素：
1. 主题范围（topic area）
2. 能回答的问题类型（question types）
3. 关键术语/特性（key terms/features）

这让 Agent 在阅读摘要时就能判断是否应该进入该分支，实现了论文中的"路由决策点"。

---

### 6. `skill_builder.py` — 技能树构建器

**作用**：将聚类层级物化为文件系统结构，生成 SKILL.md、INDEX.md 和 documents.json。

**实现原理**：

```
ClusterNode 树
      │
      ▼ SkillBuilder.build()
      │
┌─────┼─────────────────────────────┐
│     │                              │
│  documents.json                  skills/
│  {doc_id: {title, content}}       │
│                                   ├── skill-01-label/
│                                   │   ├── SKILL.md       ← 根节点
│                                   │   ├── group-00-label/
│                                   │   │   └── INDEX.md   ← 叶节点
│                                   │   └── group-01-label/
│                                   │       └── INDEX.md
│                                   └── skill-02-label/
│                                       └── SKILL.md
└───────────────────────────────────┘
```

**三种文件类型**：

1. **SKILL.md（根级别）**：YAML frontmatter（name, description, level, num_documents）+ 子组列表（每个子组的目录名、文档数、描述摘要）+ 导航指令

2. **INDEX.md（中间/叶级别）**：YAML frontmatter + 子组列表或文档列表 + 导航指令

3. **documents.json**：全量文档存储，按 doc_id 索引，供 `get_document` 工具查询

**关键设计决策**（与论文一致）：

- **导航元数据与文档内容分离**：SKILL.md/INDEX.md 只有几KB（摘要+ID），documents.json 存储完整内容。Agent 浏览导航文件时 token 开销极低，只在确定目标后才通过 get_document 读取全文

- **渐进式披露**：Agent 启动时只看到技能名和一行描述（约200 tokens），选中后才加载 SKILL.md，进一步钻取才看 INDEX.md，最终才 get_document 拉取全文

- **YAML frontmatter**：标准化元数据格式，便于程序化解析（文件名、描述、层级、文档数）

---

### 7. `navigator.py` — 导航 Agent

**作用**：实现论文的在线服务阶段——LLM Agent 通过两个工具浏览技能层级，找到相关文档并生成回答。

**实现原理**：

#### Agent 工具设计

```
Agent 拥有两个工具：
┌──────────────────────────────────────────────────┐
│ view_file(path)                                  │
│   → 读取 SKILL.md 或 INDEX.md                    │
│   → 了解层级结构，做路由决策                       │
│   → 低 token 成本（1-2KB/文件）                   │
├──────────────────────────────────────────────────┤
│ get_document(doc_id)                             │
│   → 从 documents.json 获取完整文档                │
│   → 只在确定目标后调用                            │
│   → 高 token 成本但精确                           │
└──────────────────────────────────────────────────┘
```

论文中这两个工具分别叫 `code_execution`（浏览文件）和 `get_document`，实现保持了一致的设计。

#### 导航循环 (`answer_query`)

```
用户查询
   │
   ▼ 构建初始上下文（技能概览）
   │
   ┌─→ Agent 调用 LLM ─────────────────┐
   │    │                                │
   │    ├─ 生成工具调用 → 执行工具 ──────┤
   │    │   view_file / get_document     │
   │    │                                │
   │    └─ 无工具调用 → 提取最终答案 ────┘
   │                                      │
   │  上下文追加工具结果                   │
   │                                      │
   └──── 继续下一轮 ←────────────────────┘
   
   终止条件：Agent 不再调用工具 或 达到 max_turns
```

**多轮 Agent 循环的关键实现**：

1. **初始上下文构建** (`_build_skill_overview`)：列出所有技能名+描述+路径，让 Agent 看到"森林全貌"
2. **LLM 函数调用** (`_call_llm`)：发送 messages + tools 定义，解析返回的 tool_calls
3. **工具执行**：view_file 读取文件系统（带路径安全检查），get_document 查询 doc_store
4. **结果回传**：工具执行结果以 `role: "tool"` 消息追加到上下文
5. **答案提取** (`_extract_answer`)：从消息历史中找到最后一个无工具调用的 assistant 消息

**支持的行为模式**（与论文 case study 一致）：

- **直接下降**（Direct Descent）：4步直达目标文档
  ```
  SKILL.md → 选择子组 → INDEX.md → get_document → 回答
  ```

- **跨分支综合**（Cross-branch Synthesis）：从多个子主题组合证据
  ```
  SKILL.md → 分支A/INDEX.md → get_document(doc1)
           → 分支B/INDEX.md → get_document(doc2)
           → 综合回答
  ```

- **定向回溯**（Targeted Backtracking）：发现无效分支后回到上层探索其他分支

---

### 8. `compile.py` — 编译管线编排

**作用**：将上述所有模块串联起来，实现完整的五步编译管线。

**实现原理**：

```
[1/5] load_documents()     → 加载文档
[2/5] embed_backend.embed() → 生成嵌入向量
[3/5] HierarchicalClusterer.cluster() → 层级聚类
[4/5] ClusterSummarizer.summarize_documents()  → 文档摘要
      ClusterSummarizer.summarize_clusters()    → 聚类摘要+标签
[5/5] SkillBuilder.build()  → 构建技能树文件
```

- 使用 `asyncio.run()` 在同步入口中启动异步管线
- LLM 客户端在 finally 块中确保关闭 aiohttp session
- 每步输出日志和计时，便于调试和性能分析

---

### 9. `__main__.py` — CLI 入口

**作用**：提供命令行接口，支持 `compile` 和 `query` 两个子命令。

**实现原理**：

使用 `argparse` 的子命令系统：

```bash
# 编译
python -m corpus2skill compile --input ./corpus --output ./output --p 10

# 单次查询
python -m corpus2skill query --output ./output --query "如何更改货币？"

# 交互式查询
python -m corpus2skill query --output ./output --interactive
```

- `cmd_compile`：构建 CompileConfig，调用 `compile_corpus()`
- `cmd_query`：构建 ServeConfig，创建 NavigatorAgent
  - `--interactive` 模式：进入 REPL 循环，持续接受用户输入
  - 普通模式：单次查询后退出

---

### 10. `scripts/` — 演示和测试脚本

| 脚本 | 用途 | 是否需要 LLM |
|------|------|:---:|
| `demo_no_llm.py` | 用 mock 摘要验证编译管线 | ❌ |
| `demo.py` | 完整端到端演示（编译+查询） | ✅ |
| `generate_test_corpus.py` | 生成51篇9主题大型测试语料 | ❌ |

`demo_no_llm.py` 的价值在于：无需启动 LLM 服务器即可验证嵌入、聚类、技能树构建的正确性，用文档标题作为 mock 摘要。

---

## 三、数据流全景图

```
用户语料 (.txt/.md/.json/.jsonl)
     │
     ▼ loader.py
Document[] (doc_id, title, content)
     │
     ▼ embedder.py
np.ndarray (n_docs, dim)  ← TF-IDF+SVD 或 Sentence-Transformer
     │
     ▼ clustering.py
ClusterNode[] (层级树，含 doc_ids, children, embedding)
     │
     ▼ summarizer.py (异步 LLM)
ClusterNode[] (填充 summary, label)
     │
     ▼ skill_builder.py
文件系统:
  skills/
    skill-XX-label/SKILL.md       ← Agent 第一眼看到
    group-XX-label/INDEX.md       ← Agent 钻取后看到
  documents.json                  ← get_document 查询
     │
     ▼ navigator.py
用户查询 → Agent 浏览层级 → get_document → 回答
```

每一步的数据转换都有明确的输入输出类型，模块间通过 `Document`、`ClusterNode`、`np.ndarray` 三种核心数据结构传递，实现了论文中从"语料库"到"可导航技能树"再到"Agent 精准回答"的完整闭环。


