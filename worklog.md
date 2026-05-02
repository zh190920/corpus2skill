---
Task ID: 1
Agent: main
Task: 修复 navigator LLM API tool calling 格式错误 + 全面中文化 Corpus2Skill 系统

Work Log:
- 读取并分析了所有源码文件：navigator.py, summarizer.py, skill_builder.py, embedder.py, config.py, compile.py, __main__.py, loader.py, clustering.py, demo scripts
- 定位了 LLM API 错误根因：国产 API（如智谱/ChatGLM）不支持 OpenAI tools 格式，报错 "Input should be 'function'"
- 修复 navigator.py：改进策略自动检测逻辑，tools/functions 失败时自动降级到 react（纯文本工具调用）
- 全面中文化 navigator.py：系统提示词、工具描述、ReAct 提示词、日志消息
- 全面中文化 summarizer.py：文档摘要提示词、聚类摘要提示词、标签生成提示词、系统提示词
- 全面中文化 skill_builder.py：SKILL.md/INDEX.md 模板（目录、子分组、导航说明、文档列表）
- 适配中文 embedder.py：TF-IDF 后端新增 chinese 语言模式，使用字符级 n-gram 分析器（无需分词器）
- 更新 config.py：新增 language 参数（默认 "chinese"），更新默认 sentence 模型为中文模型
- 更新 loader.py：从 Markdown 内容中提取第一个 # 标题作为文档标题（替代文件名 .title()）
- 创建 20 个中文测试文档（test_corpus_zh/）：覆盖支付、域名、电商、配送、预订、餐厅、SEO、性能、会员、账户、隐私、邮件营销、博客、分析、移动应用、POS、在线课程
- 更新 demo_no_llm.py：使用中文语料库，支持 pypinyin 生成拼音标签
- 更新 demo.py：中文查询示例，默认使用 react 策略
- 更新 __main__.py CLI：中文帮助信息，新增 --language 参数
- 更新 compile.py：传递 language 参数到嵌入后端
- 安装 pypinyin 依赖用于中文标题转拼音标签
- 成功验证离线编译：20 个中文文档 → 3 个技能 → SKILL.md/INDEX.md 全中文输出

Stage Summary:
- 修复了 navigator LLM API 400 错误：自动降级策略 tools → functions → react
- 完成全面中文化：所有提示词、模板、日志、CLI 均已改为中文
- 中文 TF-IDF 使用字符级 n-gram，无需分词器即可工作
- 创建了 20 篇中文测试语料，离线编译验证通过
- 版本从 1.0.0 升级到 1.1.0
