import heapq
import math

from kernel_mind.db.models import Graph
from kernel_mind.retrieval.operations import compute_operation_match_score
from kernel_mind.retrieval.rank import compute_query_overlap

DEBUG = False
# DEPTH_DECAY = {
#     0: 1.0,
#     1: 0.75,
#     2: 0.45,
#     3: 0.20,
# }

DEPTH_DECAY = {
    0: 1.0,
    1: 0.9,
    2: 0.7,
    3: 0.5,
}


def get_decay(depth: int) -> float:
    return DEPTH_DECAY.get(depth, 0.05)


def compute_weighted_connectivity(node) -> float:
    outgoing = sum(edge.weight for edge in node.calls)

    incoming = sum(edge.weight for edge in node.called_by)

    return outgoing + incoming


def expand_context(
    seed_results: list[dict],
    graph: Graph,
    query: str,
    max_depth: int = 2,
    max_nodes: int = 25,
) -> list[dict]:
    """
        Query-aware graph expansion.

        Expansion now incorporates:
        - propagation score
        - semantic edge weights
        - depth decay
        - query-conditioned traversal boosts

    ps preserve:
        - workflow coherence
        - query locality
        - semantic intent alignment
    """

    best_scores = {}

    results: list[dict] = []
    result_index: dict[str, int] = {}

    # -------------------------------------------------
    # Priority queue
    # (-score, depth, fqn, propagated_score)
    # -------------------------------------------------

    queue = []

    # -------------------------------------------------
    # Seed queue
    # -------------------------------------------------

    for item in seed_results:
        chunk = item["chunk"]

        seed_score = item["score"]

        heapq.heappush(
            queue,
            (
                -seed_score,
                0,
                chunk.fqn,
                seed_score,
            ),
        )

    # -------------------------------------------------
    # Expansion loop
    # -------------------------------------------------

    while queue and len(results) < max_nodes:
        (
            neg_score,
            depth,
            current_fqn,
            propagated_score,
        ) = heapq.heappop(queue)

        # -------------------------------------------------
        # Strongest-path retention
        # -------------------------------------------------

        existing = best_scores.get(current_fqn)

        if existing is not None and existing >= propagated_score:
            continue

        best_scores[current_fqn] = propagated_score

        # Unresolved call targets (externals, builtins) exist in the graph
        # only as placeholder nodes with no chunk behind them. They cannot be
        # shown to the reranker or the LLM, so they must not use up the
        # expansion budget.
        if current_fqn not in graph.nodes or graph.get_node_type(current_fqn) is None:
            continue

        # -------------------------------------------------
        # Node degree
        # -------------------------------------------------

        degree = graph.compute_weighted_connectivity(current_fqn)

        # -------------------------------------------------
        # Store expanded node
        # -------------------------------------------------

        # A node can be reached again via a stronger path. Update its
        # entry instead of appending a duplicate (duplicates used to take
        # several of the final top-k slots); its neighbours are still
        # re-expanded below with the stronger score.
        if current_fqn in result_index:
            entry = results[result_index[current_fqn]]
            entry["propagated_score"] = round(propagated_score, 4)
            entry["depth"] = min(entry["depth"], depth)
        else:
            result_index[current_fqn] = len(results)
            results.append(
                {
                    "fqn": current_fqn,
                    "type": graph.get_node_type(current_fqn),
                    "depth": depth,
                    "calls": graph.get_calls(current_fqn),
                    "called_by": graph.get_called_by(current_fqn),
                    "propagated_score": round(
                        propagated_score,
                        4,
                    ),
                    "degree": degree,
                }
            )

        # -------------------------------------------------
        # Debug
        # -------------------------------------------------
        if DEBUG:
            print(
                f"[EXPAND] "
                f"depth={depth} "
                f"score={round(propagated_score, 4)} "
                f"node={current_fqn}"
            )

        # -------------------------------------------------
        # Stop expansion
        # -------------------------------------------------

        if depth >= max_depth:
            continue

        # =================================================
        # Expand CALLEES
        #
        # Forward execution flow
        # =================================================

        for edge in graph.get_calls(current_fqn):
            if graph.get_node_type(edge["target"]) is None:
                continue

            # ---------------------------------------------
            # Operation-aware traversal gating
            # ---------------------------------------------

            operation_score = compute_operation_match_score(
                query=query,
                fqn=edge["target"],
            )

            # Strong mismatch:
            # skip semantic sibling pollution
            # if operation_score < -0.35:
            #     continue
            mismatch_penalty = 1.0

            if operation_score < 0:
                mismatch_penalty *= 0.65

            # ---------------------------------------------
            # Query-aware traversal boost
            # ---------------------------------------------

            query_overlap = compute_query_overlap(
                query=query,
                fqn=edge["target"],
            )

            query_multiplier = 1.0 + min(
                query_overlap,
                1.5,
            )

            # ---------------------------------------------
            # Propagation
            # ---------------------------------------------

            edge_adjusted_score = (
                propagated_score
                * edge["weight"]
                * get_decay(depth + 1)
                * query_multiplier
                * mismatch_penalty
            )

            # ---------------------------------------------
            # Operation bonus
            # ---------------------------------------------

            edge_adjusted_score *= 1.0 + max(operation_score, 0) * 0.15

            existing = best_scores.get(edge["target"])

            if existing is None or edge_adjusted_score > existing:
                heapq.heappush(
                    queue,
                    (
                        -edge_adjusted_score,
                        depth + 1,
                        edge["target"],
                        edge_adjusted_score,
                    ),
                )

        # =================================================
        # Expand CALLERS
        #
        # Reverse traversal
        #
        # Caller expansion intentionally weaker
        # to reduce semantic drift.
        # =================================================

        for edge in graph.get_called_by(current_fqn):
            if edge["target"] not in graph.nodes:
                continue

            # ---------------------------------------------
            # Operation-aware traversal gating
            # ---------------------------------------------

            operation_score = compute_operation_match_score(
                query=query,
                fqn=edge["target"],
            )

            # Strong mismatch:
            # suppress semantic sibling drift
            mismatch_penalty = 1.0

            if operation_score < 0:
                mismatch_penalty *= 0.65

            # ---------------------------------------------
            # Connectivity hub suppression
            # ---------------------------------------------

            connectivity = graph.get_degree(edge["target"])

            hub_penalty = 1 / math.log2(connectivity + 2)

            # ---------------------------------------------
            # Query-aware traversal boost
            # ---------------------------------------------

            query_overlap = compute_query_overlap(
                query=query,
                fqn=edge["target"],
            )

            query_multiplier = 1.0 + min(
                query_overlap,
                1.25,
            )

            # ---------------------------------------------
            # Propagation
            # ---------------------------------------------

            edge_adjusted_score = (
                propagated_score
                * edge["weight"]
                * get_decay(depth + 1)
                * hub_penalty
                * query_multiplier
                * 0.45
                * mismatch_penalty
            )

            # ---------------------------------------------
            # Operation bonus
            # ---------------------------------------------

            edge_adjusted_score *= 1.0 + max(operation_score, 0) * 0.15

            existing = best_scores.get(edge["target"])

            if existing is None or edge_adjusted_score > existing:
                heapq.heappush(
                    queue,
                    (
                        -edge_adjusted_score,
                        depth + 1,
                        edge["target"],
                        edge_adjusted_score,
                    ),
                )

    return results
