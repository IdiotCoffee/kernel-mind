"""Chunk-level precision/recall against labeled expected FQNs."""

from __future__ import annotations

import json
import argparse
from pathlib import Path

from kernel_mind.download.scan_repo import get_python_files
from kernel_mind.graph.build_graph import build_graph
from kernel_mind.indexing.build_repository import build_repository
from kernel_mind.indexing.repository_runtime import RepositoryRuntime
from kernel_mind.parser.python.parser import parse_python_file
from kernel_mind.retrieval.pipeline import retrieve_context
from kernel_mind.utils.device import get_device

DATASET_PATH = (
    Path(__file__).resolve().parents[1] / "datasets" / "auth_workflows.json"
)
REPO_PATH = Path("repos/full-stack-fastapi-template")
REPO_ID = "full-stack-fastapi-template"

# Eval-only knobs (do not change production defaults in retrieve_context)
EVAL_RETRIEVAL_TOP_K = 5
EVAL_EXPANSION_DEPTH = 2
EVAL_EXPANSION_NODES = 25
EVAL_FINAL_TOP_K = 3  # closer to typical |expected|; raises precision vs always-4

runtime = None


def load_chunks(repo_path: Path):
    chunks = []
    files = list(get_python_files(str(repo_path)))
    print(f"\nPython files found: {len(files)}")
    for file_path in files:
        try:
            chunks.extend(parse_python_file(path=file_path, repo_path=str(repo_path)))
        except Exception as e:
            print(f"\nFailed parsing:\n{file_path}\n{e}")
    return chunks


def get_or_build_runtime(repo_id: str, repo_path: Path):
    device = get_device()
    storage = Path(".kernelmind") / "repos" / repo_id
    if storage.exists():
        print(f"Loading cached runtime: {repo_id} (device={device})")
        return RepositoryRuntime.load(repo_id, device=device)

    if not repo_path.is_dir():
        raise SystemExit(
            f"Repo not found at {repo_path}. Clone it first, or index via the UI."
        )

    print(f"Building runtime from {repo_path} (device={device})…")
    chunks = load_chunks(repo_path)
    if not chunks:
        raise SystemExit("No chunks parsed — cannot evaluate retrieval.")
    graph = build_graph(chunks)
    result = build_repository(
        repo_id=repo_id,
        chunks=chunks,
        graph=graph,
        device=device,
    )
    return result["runtime"]


def compute_precision(retrieved: set[str], expected: set[str]) -> float:
    if not retrieved:
        return 0.0
    return len(retrieved.intersection(expected)) / len(retrieved)


def compute_recall(retrieved: set[str], expected: set[str]) -> float:
    if not expected:
        return 0.0
    return len(retrieved.intersection(expected)) / len(expected)


def run_retrieval(
    question: str,
    *,
    expansion_depth: int,
    expansion_nodes: int,
    final_top_k: int,
    callee_completion: bool = True,
    use_bm25: bool = True,
    use_cross_encoder: bool = True,
):
    results = retrieve_context(
        query=question,
        runtime=runtime,
        retrieval_top_k=EVAL_RETRIEVAL_TOP_K,
        expansion_depth=expansion_depth,
        expansion_nodes=expansion_nodes,
        final_top_k=final_top_k,
        callee_completion=callee_completion,
        use_bm25=use_bm25,
        use_cross_encoder=use_cross_encoder,
    )
    return [item["fqn"] for item in results]


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate labeled code retrieval precision and recall.")
    parser.add_argument("--repo-id", default=REPO_ID)
    parser.add_argument("--repo-path", type=Path, default=REPO_PATH)
    parser.add_argument("--benchmark", type=Path, default=DATASET_PATH)
    parser.add_argument("--limit", type=int, help="Evaluate only the first N matching questions.")
    parser.add_argument("--matrix", action="store_true", help="Run the graph and top-K configurations used in the presentation table.")
    parser.add_argument("--component-ablation", action="store_true", help="Compare BM25 and cross-encoder on/off with graph expansion enabled.")
    parser.add_argument("--final-top-k", type=int, default=EVAL_FINAL_TOP_K)
    parser.add_argument("--expansion-depth", type=int, default=EVAL_EXPANSION_DEPTH)
    parser.add_argument("--expansion-nodes", type=int, default=EVAL_EXPANSION_NODES)
    return parser.parse_args()


def evaluate_retrieval(args=None):
    global runtime
    args = args or parse_args()
    print("\nLoading repository runtime...\n")
    runtime = get_or_build_runtime(args.repo_id, args.repo_path)

    with args.benchmark.open(encoding="utf-8") as f:
        dataset = json.load(f)
    dataset = [sample for sample in dataset if sample.get("repo_id", args.repo_id) == args.repo_id]
    if args.limit is not None:
        dataset = dataset[:args.limit]
    if not dataset:
        raise SystemExit(f"No benchmark questions for repo-id '{args.repo_id}' in {args.benchmark}.")

    if args.component_ablation:
        cases = [
            ("BM25 + cross-encoder", True, True),
            ("BM25 only", True, False),
            ("Cross-encoder only", False, True),
            ("Neither", False, False),
        ]
    elif args.matrix:
        cases = [
            ("Graph expansion off", 0, EVAL_FINAL_TOP_K),
            ("Graph expansion on", EVAL_EXPANSION_DEPTH, EVAL_FINAL_TOP_K),
            ("K = 10", EVAL_EXPANSION_DEPTH, 10),
            ("K = 5", EVAL_EXPANSION_DEPTH, 5),
            ("K = 4", EVAL_EXPANSION_DEPTH, 4),
        ]
    else:
        cases = [("Configured retrieval", args.expansion_depth, args.final_top_k)]

    results_by_case = []
    if args.component_ablation:
        for name, use_bm25, use_cross_encoder in cases:
            precision_scores, recall_scores = [], []
            for index, sample in enumerate(dataset, start=1):
                print(f"Scoring {name}: {index}/{len(dataset)}", flush=True)
                ranked = run_retrieval(
                    sample["question"],
                    expansion_depth=args.expansion_depth,
                    expansion_nodes=args.expansion_nodes,
                    final_top_k=args.final_top_k,
                    callee_completion=False,
                    use_bm25=use_bm25,
                    use_cross_encoder=use_cross_encoder,
                )
                expected = set(sample["expected_chunks"])
                retrieved = set(ranked)
                precision_scores.append(compute_precision(retrieved, expected))
                recall_scores.append(compute_recall(retrieved, expected))
            results_by_case.append((
                name,
                sum(precision_scores) / len(precision_scores),
                sum(recall_scores) / len(recall_scores),
            ))
    elif args.matrix:
        # final_top_k only truncates the cross-encoder's ranked output. Score
        # each query once per graph setting at K=10, then use prefixes for the
        # K sweep. Disable callee completion here so each K is a true cutoff.
        depths = {0, EVAL_EXPANSION_DEPTH}
        scored = {depth: [] for depth in depths}
        for index, sample in enumerate(dataset, start=1):
            print(f"Scoring {index}/{len(dataset)}", flush=True)
            for depth in depths:
                scored[depth].append(run_retrieval(
                    sample["question"],
                    expansion_depth=depth,
                    expansion_nodes=args.expansion_nodes,
                    final_top_k=10,
                    callee_completion=False,
                ))

        for case_name, depth, k in cases:
            precision_scores, recall_scores = [], []
            for sample, ranked in zip(dataset, scored[depth], strict=True):
                retrieved = set(ranked[:k])
                expected = set(sample["expected_chunks"])
                precision_scores.append(compute_precision(retrieved, expected))
                recall_scores.append(compute_recall(retrieved, expected))
            results_by_case.append((
                case_name,
                sum(precision_scores) / len(precision_scores),
                sum(recall_scores) / len(recall_scores),
            ))
    else:
        for case_name, expansion_depth, final_top_k in cases:
            all_precisions = []
            all_recalls = []
            for sample in dataset:
                question = sample["question"]
                expected_chunks = set(sample["expected_chunks"])
                retrieved_chunks = set(run_retrieval(
                    question,
                    expansion_depth=expansion_depth,
                    expansion_nodes=args.expansion_nodes,
                    final_top_k=final_top_k,
                ))

                precision = compute_precision(retrieved_chunks, expected_chunks)
                recall = compute_recall(retrieved_chunks, expected_chunks)
                all_precisions.append(precision)
                all_recalls.append(recall)

                print(f"QUESTION:\n{question}\n")
                print("EXPECTED CHUNKS:")
                for chunk in sorted(expected_chunks):
                    print(f"  - {chunk}")
                print("\nRETRIEVED CHUNKS:")
                for chunk in sorted(retrieved_chunks):
                    print(f"  - {chunk}")
                print("\nMETRICS:")
                print(f"  Precision: {precision:.3f}")
                print(f"  Recall:    {recall:.3f}")
                print("\n--------------------------------------\n")

            avg_precision = sum(all_precisions) / len(all_precisions)
            avg_recall = sum(all_recalls) / len(all_recalls)
            results_by_case.append((case_name, avg_precision, avg_recall))
            print(f"Average Precision: {avg_precision:.3f}")
            print(f"Average Recall:    {avg_recall:.3f}")

    if args.matrix or args.component_ablation:
        print(f"\nRESULTS ({len(dataset)} questions; repo={args.repo_id})")
        print(f"{'Configuration':<24} {'Precision':>10} {'Recall':>10}")
        for name, precision, recall in results_by_case:
            print(f"{name:<24} {precision:>10.3f} {recall:>10.3f}")


if __name__ == "__main__":
    evaluate_retrieval(parse_args())
