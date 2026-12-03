"""Run Kernel Mind retrieve+generate over a benchmark JSON file."""

from __future__ import annotations

import json
from pathlib import Path

from kernel_mind.generation.answer_generator import AnswerGenerator
from kernel_mind.generation.providers.factory import ProviderFactory, ProviderType
from kernel_mind.retrieval.pipeline import retrieve_context
from kernel_mind.routing.classifier import QueryClassifier
from kernel_mind.routing.confidence import compute_confidence


def generate_eval_samples(
    runtime,
    benchmark_path,
    *,
    answer_provider: str = "ollama",
    answer_model: str | None = None,
    api_key: str | None = None,
    limit: int | None = None,
    retrieval_top_k: int = 5,
    expansion_depth: int = 2,
    expansion_nodes: int = 25,
    final_top_k: int = 4,
):
    """
    For each benchmark question: retrieve contexts, generate an answer.

    Uses evaluation_mode=True so answers omit citation boilerplate that
    confuses faithfulness judging.

    Full answers are always stored for RAGAS; only the terminal progress
    lines stay short.
    """
    with Path(benchmark_path).open(encoding="utf-8") as f:
        benchmarks = json.load(f)

    # Multi-repo benchmarks (e.g. repository_qa_75.json) tag each question
    # with repo_id: only ask the questions about the indexed repo.
    benchmarks = [
        b for b in benchmarks if b.get("repo_id") in (None, runtime.repo_id)
    ]

    if limit is not None:
        benchmarks = benchmarks[:limit]

    total = len(benchmarks)
    print(f"\nBenchmark: {total} questions\n")
    for i, benchmark in enumerate(benchmarks, start=1):
        print(f"  {i}. {benchmark['question']}")
    print()

    provider_type = ProviderType(answer_provider)
    if provider_type == ProviderType.OLLAMA:
        provider = ProviderFactory.create(
            provider_type, model=answer_model or "llama3.1"
        )
    else:
        provider = ProviderFactory.create(
            provider_type, api_key=api_key, model=answer_model
        )

    generator = AnswerGenerator(provider=provider)
    classifier = QueryClassifier()
    samples = []

    for i, benchmark in enumerate(benchmarks, start=1):
        question = benchmark["question"]
        print(f"[{i}/{total}] Answering: {question}")

        mode = classifier.classify(question)

        retrieval_results = retrieve_context(
            query=question,
            runtime=runtime,
            retrieval_top_k=retrieval_top_k,
            expansion_depth=expansion_depth,
            expansion_nodes=expansion_nodes,
            final_top_k=final_top_k,
        )

        contexts = []
        for item in retrieval_results:
            chunk = runtime.chunk_lookup.get(item["fqn"])
            if chunk and getattr(chunk, "code", None):
                contexts.append(chunk.code)

        confidence = compute_confidence(retrieval_results)

        answer = generator.generate(
            query=question,
            results=retrieval_results,
            runtime=runtime,
            evaluation_mode=True,
            mode=mode,
            confidence=confidence,
            stream=False,
        )
        if not isinstance(answer, str):
            answer = str(answer)

        samples.append(
            {
                "id": benchmark.get("id"),
                "question": question,
                "answer": answer,  # full text — used by RAGAS
                "contexts": contexts,
                "ground_truth": benchmark.get("ground_truth", ""),
                "expected_chunks": benchmark.get("expected_chunks", []),
                "retrieved_fqns": [item["fqn"] for item in retrieval_results],
            }
        )
        print(f"[{i}/{total}] answered ({len(answer)} chars, mode={mode.value})")

    print(f"\nAll {total} questions answered. Full answers kept for evaluation.\n")
    return samples
