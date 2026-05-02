"""
CLI entry point for Corpus2Skill.

Usage:
    # Compile a corpus
    python -m corpus2skill compile --input ./corpus --output ./output

    # Query using navigation
    python -m corpus2skill query --output ./output --query "How do I add a domain?"

    # Interactive mode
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
    """Run the compilation pipeline."""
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
        llm_base_url=args.llm_url,
        llm_api_key=args.llm_key,
        llm_model=args.llm_model,
        llm_max_concurrent=args.llm_concurrent,
        compact=args.compact,
    )

    asyncio.run(compile_corpus(config))


def cmd_query(args):
    """Run a query against the compiled skill tree."""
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
                print("\n🧭 Corpus2Skill Navigator - Interactive Mode")
                print("Type your question (or 'quit' to exit):\n")
                while True:
                    try:
                        query = input("❓ Query: ").strip()
                    except (EOFError, KeyboardInterrupt):
                        break
                    if query.lower() in ("quit", "exit", "q"):
                        break
                    if not query:
                        continue

                    result = await agent.answer_query(query)
                    print(f"\n📝 Answer:\n{result['answer']}")
                    print(f"\n📊 Stats: {result['turns']} turns, "
                          f"{len(result['documents_retrieved'])} docs, "
                          f"{result['elapsed']:.1f}s")
                    print()
            else:
                if not args.query:
                    print("Error: --query is required in non-interactive mode")
                    sys.exit(1)

                result = await agent.answer_query(args.query)
                print(f"\n📝 Answer:\n{result['answer']}")
                print(f"\n📊 Stats: {result['turns']} turns, "
                      f"{len(result['documents_retrieved'])} docs, "
                      f"{result['elapsed']:.1f}s")
        finally:
            await agent.close()

    asyncio.run(_run())


def main():
    parser = argparse.ArgumentParser(
        prog="corpus2skill",
        description="Corpus2Skill - Don't Retrieve, Navigate!",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # --- Compile command ---
    compile_parser = subparsers.add_parser("compile", help="Compile a document corpus into a skill tree")
    compile_parser.add_argument("--input", "-i", required=True, help="Input directory with documents")
    compile_parser.add_argument("--output", "-o", required=True, help="Output directory")
    compile_parser.add_argument("--p", type=int, default=10, help="Branching ratio (default: 10)")
    compile_parser.add_argument("--max-top", type=int, default=8, help="Max top-level skills (default: 8)")
    compile_parser.add_argument("--min-size", type=int, default=3, help="Min cluster size (default: 3)")
    compile_parser.add_argument("--max-chars", type=int, default=8000, help="Max chars per document (default: 8000)")
    compile_parser.add_argument("--embed-backend", default="tfidf", choices=["tfidf", "sentence"],
                                help="Embedding backend (default: tfidf)")
    compile_parser.add_argument("--embed-model", default="all-MiniLM-L6-v2", help="Sentence-transformer model")
    compile_parser.add_argument("--embed-dim", type=int, default=256, help="Embedding dimension for TF-IDF (default: 256)")
    compile_parser.add_argument("--llm-url", default="http://localhost:11434/v1", help="LLM API base URL")
    compile_parser.add_argument("--llm-key", default=None, help="LLM API key")
    compile_parser.add_argument("--llm-model", default="qwen2.5:7b", help="LLM model name")
    compile_parser.add_argument("--llm-concurrent", type=int, default=16, help="Max concurrent LLM calls")
    compile_parser.add_argument("--compact", action="store_true", help="Compact mode (merge leaf INDEX.md)")
    compile_parser.add_argument("-v", "--verbose", action="store_true", help="Verbose logging")

    # --- Query command ---
    query_parser = subparsers.add_parser("query", help="Query using navigation agent")
    query_parser.add_argument("--output", "-o", required=True, help="Compiled output directory")
    query_parser.add_argument("--query", "-q", help="Query string")
    query_parser.add_argument("--interactive", action="store_true", help="Interactive mode")
    query_parser.add_argument("--llm-url", default="http://localhost:11434/v1", help="LLM API base URL")
    query_parser.add_argument("--llm-key", default=None, help="LLM API key")
    query_parser.add_argument("--llm-model", default="qwen2.5:7b", help="LLM model name")
    query_parser.add_argument("--max-turns", type=int, default=10, help="Max navigation turns (default: 10)")
    query_parser.add_argument("--tool-strategy", default="auto",
                                choices=["auto", "tools", "functions", "react"],
                                help="Tool calling strategy: auto(自动降级)/tools/functions/react")
    query_parser.add_argument("-v", "--verbose", action="store_true", help="Verbose logging")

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
