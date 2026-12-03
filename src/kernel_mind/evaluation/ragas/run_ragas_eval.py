"""
Standard RAGAS evaluation for Kernel Mind answers.

Usage:
  uv sync --extra eval
  uv run python -m kernel_mind.evaluation.ragas.run_ragas_eval \\
      --repo-id full-stack-fastapi-template --limit 5

What it measures (default):
  - faithfulness: answer claims supported by retrieved context?
  - answer relevancy: does the answer address the question that was asked?
  - context precision (no ref): retrieved chunks useful for the answer?
  - context recall: retrieved context covers the ground-truth reference?
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from ragas import evaluate
from ragas.metrics import (
    Faithfulness,
    LLMContextPrecisionWithoutReference,
    LLMContextRecall,
    ResponseRelevancy,
)
from ragas.run_config import RunConfig

from kernel_mind.evaluation.ragas.build_dataset import build_ragas_dataset
from kernel_mind.evaluation.ragas.config import DEFAULT_BENCHMARK, EVAL_CONFIGS
from kernel_mind.evaluation.ragas.generate_eval_samples import generate_eval_samples
from kernel_mind.evaluation.ragas.provider_factory import (
    build_evaluator,
    build_judge_embeddings,
)
from kernel_mind.indexing.repository_runtime import RepositoryRuntime
from kernel_mind.utils.device import get_device


def _load_or_build_runtime(repo_id: str, repo_path: str | None, rebuild: bool):
    from kernel_mind.download.scan_repo import get_python_files
    from kernel_mind.graph.build_graph import build_graph
    from kernel_mind.indexing.build_repository import build_repository
    from kernel_mind.parser.python.parser import parse_python_file

    device = get_device()
    storage = Path(".kernelmind") / "repos" / repo_id

    if not rebuild and storage.exists():
        print(f"Loading cached runtime: {repo_id} (device={device})")
        return RepositoryRuntime.load(repo_id, device=device)

    if not repo_path:
        raise SystemExit(
            f"No cached index at {storage}. Pass --repo-path to build, or index via the UI first."
        )

    root = Path(repo_path)
    if not root.is_dir():
        raise SystemExit(
            f"Repo path does not exist: {repo_path}\n"
            "Clone it first, e.g.\n"
            "  git clone https://github.com/fastapi/full-stack-fastapi-template "
            "repos/full-stack-fastapi-template\n"
            "Or index via the UI, then omit --repo-path."
        )

    print(f"Building runtime from {repo_path} …")
    chunks = []
    files = list(get_python_files(repo_path))
    print(f"Python files: {len(files)}")
    if not files:
        raise SystemExit(
            f"No Python files under {repo_path}. "
            "The directory is empty or not a real clone."
        )
    for file_path in files:
        try:
            chunks.extend(parse_python_file(path=file_path, repo_path=repo_path))
        except Exception as exc:
            print(f"Parse failed: {file_path}: {exc}")

    if not chunks:
        raise SystemExit("Parsed 0 chunks — cannot build embeddings/index.")

    graph = build_graph(chunks)
    result = build_repository(
        repo_id=repo_id,
        chunks=chunks,
        graph=graph,
        device=device,
    )
    return result["runtime"]


def _parse_args():
    p = argparse.ArgumentParser(description="Run RAGAS evaluation on Kernel Mind RAG")
    p.add_argument("--repo-id", default="full-stack-fastapi-template")
    p.add_argument(
        "--repo-path",
        default=None,
        help="Path to cloned repo if index must be built (e.g. repos/full-stack-fastapi-template)",
    )
    p.add_argument("--rebuild", action="store_true", help="Force re-index")
    p.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    p.add_argument("--limit", type=int, default=None, help="Only first N questions (faster)")
    p.add_argument(
        "--evaluator",
        default="gpt4o_mini",
        choices=list(EVAL_CONFIGS),
        help="Judge LLM for RAGAS metrics (gpt4o_mini is fastest/cheapest cloud option)",
    )
    p.add_argument("--answer-provider", default="ollama", choices=["ollama", "openai", "sarvam"])
    p.add_argument("--answer-model", default=None, help="Defaults to LLM_MODEL / llama3.1")
    p.add_argument(
        "--api-key",
        default=None,
        help="API key for openai/sarvam answer provider (else OPENAI_API_KEY / SARVAM_API_KEY)",
    )
    p.add_argument(
        "--metrics",
        default="faithfulness,answer_relevancy,context_precision,context_recall",
        help="Comma list: faithfulness,answer_relevancy,context_precision,context_recall",
    )
    p.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Parallel judge workers (default: 8 for OpenAI, 2 for Ollama)",
    )
    p.add_argument(
        "--samples-out",
        type=Path,
        default=Path("eval_results/ragas_samples.json"),
        help="Cache generated Q/A/contexts here",
    )
    p.add_argument(
        "--reuse-samples",
        action="store_true",
        help="Skip retrieve+generate; load --samples-out",
    )
    p.add_argument("--no-truncate", action="store_true", help="Do not truncate contexts for judge")
    return p.parse_args()


def _build_metrics(names: list[str], evaluator_llm):
    mapping = {
        "faithfulness": lambda: Faithfulness(llm=evaluator_llm),
        # Needs embeddings as well as the judge: it compares the question with
        # questions the judge generates from the answer.
        "answer_relevancy": lambda: ResponseRelevancy(
            llm=evaluator_llm,
            embeddings=build_judge_embeddings(),
        ),
        "context_precision": lambda: LLMContextPrecisionWithoutReference(llm=evaluator_llm),
        "context_recall": lambda: LLMContextRecall(llm=evaluator_llm),
    }
    metrics = []
    for name in names:
        key = name.strip().lower()
        if key not in mapping:
            raise SystemExit(f"Unknown metric '{name}'. Choose from: {list(mapping)}")
        metrics.append(mapping[key]())
    return metrics


def main():
    import os

    from dotenv import load_dotenv

    load_dotenv()  # OPENAI_API_KEY etc. from .env; real env vars take precedence

    args = _parse_args()
    started = time.perf_counter()

    api_key = args.api_key
    if not api_key:
        if args.answer_provider == "openai" or args.evaluator == "gpt4o_mini":
            api_key = os.getenv("OPENAI_API_KEY")
        elif args.answer_provider == "sarvam":
            api_key = os.getenv("SARVAM_API_KEY")

    if args.evaluator == "gpt4o_mini" and not os.getenv("OPENAI_API_KEY"):
        raise SystemExit(
            "OPENAI_API_KEY is required for --evaluator gpt4o_mini. "
            "Export it, or use --evaluator llama_local / qwen_local."
        )

    if args.reuse_samples and args.samples_out.exists():
        print(f"Reusing samples from {args.samples_out}")
        samples = json.loads(args.samples_out.read_text(encoding="utf-8"))
        if args.limit:
            samples = samples[: args.limit]
    else:
        runtime = _load_or_build_runtime(args.repo_id, args.repo_path, args.rebuild)
        print(f"\nGenerating answers for {args.benchmark} …")
        samples = generate_eval_samples(
            runtime=runtime,
            benchmark_path=args.benchmark,
            answer_provider=args.answer_provider,
            answer_model=args.answer_model,
            api_key=api_key,
            limit=args.limit,
        )
        _write_json(args.samples_out, samples)
        print(f"Wrote samples → {args.samples_out}")

    # Truncation applies only to retrieved *contexts* sent to the judge (speed).
    # Full answers are always scored.
    dataset = build_ragas_dataset(samples, truncate_contexts=not args.no_truncate)
    print(f"\nDataset size: {len(dataset)}")

    print(f"Loading judge: {args.evaluator}")
    evaluator_llm = build_evaluator(args.evaluator)
    metric_names = [m for m in args.metrics.split(",") if m.strip()]
    metrics = _build_metrics(metric_names, evaluator_llm)

    if args.max_workers is not None:
        workers = args.max_workers
    elif EVAL_CONFIGS[args.evaluator]["provider"] == "openai":
        workers = 8
    else:
        workers = 2

    print(f"\nRunning RAGAS ({', '.join(metric_names)}, workers={workers}) …")
    results = evaluate(
        dataset=dataset,
        metrics=metrics,
        run_config=RunConfig(timeout=600, max_workers=workers),
        raise_exceptions=False,
    )

    elapsed = time.perf_counter() - started
    print("\n" + "=" * 40)
    print("RAGAS RESULTS")
    print("=" * 40)
    print(f"Judge: {args.evaluator}")
    print(f"Samples: {len(samples)}")
    print(f"Elapsed: {elapsed:.1f}s\n")
    print(results)
    print("=" * 40 + "\n")

    try:
        payload = results.to_pandas().to_dict(orient="records")
        out = Path("eval_results/ragas_results.json")
        _write_json(out, payload)
        print(f"Per-sample scores → {out}")
    except Exception as exc:
        print(f"Could not write per-sample JSON: {exc}")


def _write_json(path: Path, data) -> None:
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    except PermissionError:
        fallback = Path("eval_results") / path.name
        fallback.parent.mkdir(parents=True, exist_ok=True)
        fallback.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
        print(f"Permission denied for {path}; wrote {fallback} instead")


if __name__ == "__main__":
    main()
