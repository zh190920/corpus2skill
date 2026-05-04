"""
Corpus2Skill 命令行入口。

用法:
    # 编译文档语料
    python -m corpus2skill compile --input ./corpus --output ./output

    # 使用导航查询（并行 SubAgent 模式）
    python -m corpus2skill query --output ./output --query "如何添加域名?"

    # 交互模式
    python -m corpus2skill query --output ./output --interactive

    # 禁用并行 SubAgent（降级到单一 Agent）
    python -m corpus2skill query --output ./output --query "如何添加域名?" --no-parallel

    # 指定最大匹配手册数
    python -m corpus2skill query --output ./output --query "如何添加域名?" --max-manuals 5
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

from .config import CompileConfig, ServeConfig


def _safe_asyncio_run(coro):
    """Windows 安全的 asyncio.run() 封装。

    解决 Windows 上 aiohttp 的 ProactorEventLoop 关闭时报错：
    RuntimeError: Event loop is closed

    根因：asyncio.run() 结束后关闭事件循环，但 aiohttp.ClientSession
    的 __del__ 可能还在尝试清理连接。

    解决方案：在 Windows 上使用 SelectorEventLoopPolicy 替代默认的
    ProactorEventLoopPolicy，并在事件循环关闭前给待清理任务一点时间。
    """
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    return asyncio.run(coro)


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
        group_by_manual=args.group_by_manual,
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

    _safe_asyncio_run(compile_corpus(config))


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
        manual_keyword_match=args.manual_keyword_match,
        max_manuals_to_navigate=args.max_manuals,
        subagent_parallel=args.subagent_parallel,
        aggregation_strategy=args.aggregation_strategy,
    )

    async def _run():
        agent = NavigatorAgent(config)
        try:
            if args.interactive:
                print("\n🧭 Corpus2Skill 导航器 - 两阶段并行导航模式")
                print(f"   并行 SubAgent: {'开启' if config.subagent_parallel else '关闭'}")
                print(f"   最大匹配手册数: {config.max_manuals_to_navigate}")
                print(f"   结果汇总策略: {config.aggregation_strategy}")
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
                    print(f"\n📊 统计:")
                    print(f"   SubAgent 数: {result.get('num_subagents', 1)}")
                    print(f"   匹配手册: {result.get('matched_manuals', [])}")
                    print(f"   检索文档: {len(result['documents_retrieved'])} 个")
                    print(f"   耗时: {result['elapsed']:.1f}s")

                    # 显示各 SubAgent 详情
                    if result.get('subagent_results'):
                        print(f"\n📋 SubAgent 详情:")
                        for sa in result['subagent_results']:
                            print(f"   [{sa['manual_name']}] {sa['turns']} 轮, "
                                  f"{len(sa['documents_retrieved'])} 个文档, "
                                  f"分数={sa.get('match_score', 0):.3f}, "
                                  f"耗时={sa.get('elapsed', 0):.1f}s")
                    print()
            else:
                if not args.query:
                    print("错误：非交互模式下 --query 是必需的")
                    sys.exit(1)

                result = await agent.answer_query(args.query)
                print(f"\n📝 回答:\n{result['answer']}")
                print(f"\n📊 统计:")
                print(f"   SubAgent 数: {result.get('num_subagents', 1)}")
                print(f"   匹配手册: {result.get('matched_manuals', [])}")
                print(f"   检索文档: {len(result['documents_retrieved'])} 个")
                print(f"   耗时: {result['elapsed']:.1f}s")

                if result.get('subagent_results'):
                    print(f"\n📋 SubAgent 详情:")
                    for sa in result['subagent_results']:
                        print(f"   [{sa['manual_name']}] {sa['turns']} 轮, "
                              f"{len(sa['documents_retrieved'])} 个文档, "
                              f"分数={sa.get('match_score', 0):.3f}, "
                              f"耗时={sa.get('elapsed', 0):.1f}s")
        finally:
            await agent.close()

    _safe_asyncio_run(_run())


def main():
    parser = argparse.ArgumentParser(
        prog="corpus2skill",
        description="Corpus2Skill - 不要检索，导航！（两阶段并行 SubAgent 模式）",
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
    compile_parser.add_argument("--group-by-manual", action="store_true", default=True,
                                help="按手册名分组（默认开启，子文件夹视为手册）")
    compile_parser.add_argument("--no-group-by-manual", action="store_false", dest="group_by_manual",
                                help="禁用手册分组，使用混合聚类模式")
    compile_parser.add_argument("-v", "--verbose", action="store_true", help="详细日志")

    # --- 查询命令 ---
    query_parser = subparsers.add_parser("query", help="使用两阶段并行导航查询")
    query_parser.add_argument("--output", "-o", required=True, help="编译输出目录")
    query_parser.add_argument("--query", "-q", help="查询字符串")
    query_parser.add_argument("--interactive", action="store_true", help="交互模式")
    query_parser.add_argument("--llm-url", default="http://localhost:11434/v1", help="LLM API 基础 URL")
    query_parser.add_argument("--llm-key", default=None, help="LLM API 密钥")
    query_parser.add_argument("--llm-model", default="qwen2.5:7b", help="LLM 模型名称")
    query_parser.add_argument("--max-turns", type=int, default=10, help="每个 SubAgent 最大导航轮次（默认: 10）")
    query_parser.add_argument("--tool-strategy", default="auto",
                                choices=["auto", "tools", "functions", "react"],
                                help="工具调用策略: auto(自动降级)/tools/functions/react(推荐国产API)")
    query_parser.add_argument("--no-manual-match", action="store_false", dest="manual_keyword_match",
                                help="禁用 Stage 1 手册名关键词筛选")
    query_parser.add_argument("--max-manuals", type=int, default=3,
                                help="单次查询最大匹配手册数/SubAgent数（默认: 3）")
    query_parser.add_argument("--no-parallel", action="store_false", dest="subagent_parallel",
                                help="禁用并行 SubAgent，使用单一 Agent 串行模式")
    query_parser.add_argument("--aggregation", default="llm_merge",
                                choices=["llm_merge", "concat", "best"],
                                help="多 SubAgent 结果汇总策略（默认: llm_merge）")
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
