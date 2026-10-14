#!/usr/bin/env python
"""
Smoke-test CLI chat for local/dev use (not a product feature).

Usage:
  uv run python scripts/chat_cli.py <repo_id>
"""
import sys
from pathlib import Path

# Repo root on sys.path so package imports work when run as a script
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from generation.context_builder import build_context
from generation.prompt_loader import format_prompt
from generation.providers.factory import ProviderFactory
from indexing.repository_runtime import RepositoryRuntime
from retrieval.pipeline import retrieve_context
from routing.confidence import compute_confidence
from routing.modes import QueryMode
from routing.traces import build_reasoning_trace
from utils.device import get_device

MIN_ARGS = 2


def main():
    if len(sys.argv) < MIN_ARGS:
        print("Usage: uv run python scripts/chat_cli.py <repo_id>")
        print("Example: uv run python scripts/chat_cli.py full-stack-fastapi-template")
        sys.exit(1)

    repo_id = sys.argv[1]

    print(f"Loading repository: {repo_id}")
    runtime = RepositoryRuntime.load(repo_id, device=get_device())
    print(f"Loaded {len(runtime.chunks)} chunks, {len(runtime.graph.nodes)} graph nodes")
    print("\nType 'exit' or 'quit' to exit\n")

    while True:
        try:
            query = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if query.lower() in ("exit", "quit"):
            print("Goodbye!")
            break

        if not query:
            continue

        print("\n[Retrieving context...]")
        results = retrieve_context(
            query=query,
            runtime=runtime,
            retrieval_top_k=8,
            expansion_depth=3,
            expansion_nodes=35,
            final_top_k=15,
        )

        print(f"[Retrieved {len(results)} results]")

        trace = build_reasoning_trace(results, graph=runtime.graph, chunk_lookup=runtime.chunk_lookup)
        nodes = trace.get("nodes", []) if isinstance(trace, dict) else trace
        edges = trace.get("edges", []) if isinstance(trace, dict) else []
        if nodes:
            print(f"\n[Reasoning Trace] {len(nodes)} nodes, {len(edges)} edges")
            for node in nodes:
                short = node["fqn"].split(".")[-1]
                print(f"  d{node.get('depth', 0)} {short}")
            for edge in edges:
                print(
                    f"  {edge['source'].split('.')[-1]} -> {edge['target'].split('.')[-1]}"
                )

        confidence = compute_confidence(results)
        print(f"\n[Confidence] {confidence['label']} ({confidence['score']})")

        context = build_context(
            results=results,
            runtime=runtime,
            mode=QueryMode.GENERAL_QA,
            evaluation_mode=False,
        )

        prompt = format_prompt(
            mode=QueryMode.GENERAL_QA,
            query=query,
            context=context,
            confidence_label=confidence["label"],
            confidence_score=confidence["score"],
        )

        provider_instance = ProviderFactory.create_from_env()
        response = provider_instance.generate(prompt=prompt, stream=True)

        print("\n[Answer]")
        for token in response:
            print(token, end="", flush=True)
        print()


if __name__ == "__main__":
    main()
