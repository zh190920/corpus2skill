"""
Corpus2Skill 命令行入口。

用法:
    # 编译文档语料
    python -m corpus2skill compile --input ./corpus --output ./output

    # 使用导航查询
    python -m corpus2skill query --output ./output --query "如何添加域名?"

    # 交互模式
    python -m corpus2skill query --output ./output --interactive
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

from .config import CompileConfig, ServeConfig


def setup_logging(verbose: bool = False):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def cmd_compile(args):
    """运行编译流水线。"""
    from .compile import compile_corpus

    config = CompileConfig(
        input_dir=Path(args.input),
        output_dir=Path(args.output),
        branching_ratio=args.p,
        max_top_clusters=args.max_top,
        min_cluster_size=args.min_size,
        max_doc_chars=args.max_chars,
        embed_backend=args.embed_backend,
        embed_model=args.embed_model,
        embed_dim=args.embed_dim,
        language=args.language,
        llm_base_url=args.llm_url,
        llm_api_key=args.llm_key,
        llm_model=args.llm_model,
        llm_max_concurrent=args.llm_concurrent,
        compact=args.compact,
    )

    asyncio.run(compile_corpus(config))


def cmd_query(args):
    """对编译后的技能树运行查询。"""
    from .navigator import NavigatorAgent

    output_dir = Path(args.output)
    skills_dir = output_dir / "skills"

    config = ServeConfig(
        skills_dir=skills_dir,
        output_dir=output_dir,
        llm_base_url=args.llm_url,
        llm_api_key=args.llm_key,
        llm_model=args.llm_model,
        max_turns=args.max_turns,
        tool_strategy=args.tool_strategy,
    )

    async def _run():
        agent = NavigatorAgent(config)
        try:
            if args.interactive:
                print("\n🧭 Corpus2Skill 导航器 - 交互模式")
                print("输入您的问题（输入 'quit' 退出）：\n")
                while True:
                    try:
                        query = input("❓ 查询: ").strip()
                    except (EOFError, KeyboardInterrupt):
                        break
                    if query.lower() in ("quit", "exit", "q"):
                        break
                    if not query:
                        continue

                    result = await agent.answer_query(query)
                    print(f"\n📝 回答:\n{result['answer']}")
                    print(f"\n📊 统计: {result['turns']} 轮, "
                          f"{len(result['documents_retrieved'])} 个文档, "
                          f"{result['elapsed']:.1f}s")
                    print()
            else:
                if not args.query:
                    print("错误：非交互模式下 --query 是必需的")
                    sys.exit(1)

                result = await agent.answer_query(args.query)
                print(f"\n📝 回答:\n{result['answer']}")
                print(f"\n📊 统计: {result['turns']} 轮, "
                      f"{len(result['documents_retrieved'])} 个文档, "
                      f"{result['elapsed']:.1f}s")
        finally:
            await agent.close()

    asyncio.run(_run())


def main():
    parser = argparse.ArgumentParser(
        prog="corpus2skill",
        description="Corpus2Skill - 不要检索，导航！",
    )
    subparsers = parser.add_subparsers(dest="command", help="可用命令")

    # --- 编译命令 ---
    compile_parser = subparsers.add_parser("compile", help="将文档语料编译为技能树")
    compile_parser.add_argument("--input", "-i", required=True, help="包含文档的输入目录")
    compile_parser.add_argument("--output", "-o", required=True, help="输出目录")
    compile_parser.add_argument("--p", type=int, default=10, help="分支比例（默认: 10）")
    compile_parser.add_argument("--max-top", type=int, default=8, help="最大顶层技能数（默认: 8）")
    compile_parser.add_argument("--min-size", type=int, default=3, help="最小聚类大小（默认: 3）")
    compile_parser.add_argument("--max-chars", type=int, default=8000, help="每个文档最大字符数（默认: 8000）")
    compile_parser.add_argument("--embed-backend", default="tfidf", choices=["tfidf", "sentence"],
                                help="嵌入后端（默认: tfidf）")
    compile_parser.add_argument("--embed-model", default="shibing624/text2vec-base-chinese",
                                help="sentence-transformer 模型")
    compile_parser.add_argument("--embed-dim", type=int, default=256, help="TF-IDF 嵌入维度（默认: 256）")
    compile_parser.add_argument("--language", default="chinese", choices=["chinese", "english"],
                                help="文档语言（默认: chinese）")
    compile_parser.add_argument("--llm-url", default="http://localhost:11434/v1", help="LLM API 基础 URL")
    compile_parser.add_argument("--llm-key", default=None, help="LLM API 密钥")
    compile_parser.add_argument("--llm-model", default="qwen2.5:7b", help="LLM 模型名称")
    compile_parser.add_argument("--llm-concurrent", type=int, default=16, help="最大并发 LLM 调用数")
    compile_parser.add_argument("--compact", action="store_true", help="紧凑模式（合并叶子 INDEX.md）")
    compile_parser.add_argument("-v", "--verbose", action="store_true", help="详细日志")

    # --- 查询命令 ---
    query_parser = subparsers.add_parser("query", help="使用导航代理查询")
    query_parser.add_argument("--output", "-o", required=True, help="编译输出目录")
    query_parser.add_argument("--query", "-q", help="查询字符串")
    query_parser.add_argument("--interactive", action="store_true", help="交互模式")
    query_parser.add_argument("--llm-url", default="http://localhost:11434/v1", help="LLM API 基础 URL")
    query_parser.add_argument("--llm-key", default=None, help="LLM API 密钥")
    query_parser.add_argument("--llm-model", default="qwen2.5:7b", help="LLM 模型名称")
    query_parser.add_argument("--max-turns", type=int, default=10, help="最大导航轮次（默认: 10）")
    query_parser.add_argument("--tool-strategy", default="auto",
                                choices=["auto", "tools", "functions", "react"],
                                help="工具调用策略: auto(自动降级)/tools/functions/react(推荐国产API)")
    query_parser.add_argument("-v", "--verbose", action="store_true", help="详细日志")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    setup_logging(getattr(args, "verbose", False))

    if args.command == "compile":
        cmd_compile(args)
    elif args.command == "query":
        cmd_query(args)


if __name__ == "__main__":
    main()
