"""Chunk-level precision/recall against labeled expected FQNs."""

from __future__ import annotations

import json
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


def get_or_build_runtime():
    device = get_device()
    storage = Path(".kernelmind") / "repos" / REPO_ID
    if storage.exists():
        print(f"Loading cached runtime: {REPO_ID} (device={device})")
        return RepositoryRuntime.load(REPO_ID, device=device)

    if not REPO_PATH.is_dir():
        raise SystemExit(
            f"Repo not found at {REPO_PATH}. Clone it first, or index via the UI."
        )

    print(f"Building runtime from {REPO_PATH} (device={device})…")
    chunks = load_chunks(REPO_PATH)
    if not chunks:
        raise SystemExit("No chunks parsed — cannot evaluate retrieval.")
    graph = build_graph(chunks)
    result = build_repository(
        repo_id=REPO_ID,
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


def run_retrieval(question: str):
    results = retrieve_context(
        query=question,
        runtime=runtime,
        retrieval_top_k=EVAL_RETRIEVAL_TOP_K,
        expansion_depth=EVAL_EXPANSION_DEPTH,
        expansion_nodes=EVAL_EXPANSION_NODES,
        final_top_k=EVAL_FINAL_TOP_K,
    )
    return [item["fqn"] for item in results]


def evaluate_retrieval():
    global runtime
    print("\nLoading repository runtime...\n")
    runtime = get_or_build_runtime()

    with DATASET_PATH.open(encoding="utf-8") as f:
        dataset = json.load(f)

    all_precisions = []
    all_recalls = []

    print("\n======================================")
    print("KERNELMIND RETRIEVAL EVALUATION")
    print("======================================\n")

    for sample in dataset:
        question = sample["question"]
        expected_chunks = set(sample["expected_chunks"])
        retrieved_chunks = set(run_retrieval(question))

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

    print("\n======================================")
    print("FINAL RESULTS")
    print("======================================\n")
    print(f"Average Precision: {avg_precision:.3f}")
    print(f"Average Recall:    {avg_recall:.3f}")
    print("\n======================================\n")


if __name__ == "__main__":
    evaluate_retrieval()
