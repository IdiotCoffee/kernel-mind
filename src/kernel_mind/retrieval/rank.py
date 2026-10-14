import math

from kernel_mind.db.models import Graph
from kernel_mind.retrieval.finetuning import (
    CONNECTIVITY_WEIGHT,
    DEPTH_PENALTY,
    PROPAGATION_WEIGHT,
    PROXIMITY_DEPTH_0_BOOST,
    PROXIMITY_DEPTH_1_BOOST,
    TYPE_WEIGHTS,
)
from kernel_mind.retrieval.operations import (
    compute_operation_match_score,
)
from kernel_mind.retrieval.tokenizer import tokenize

# =========================================================
# Query Overlap
# =========================================================


def compute_query_overlap(
    query: str,
    fqn: str,
) -> float:
    """
    Computes lexical overlap between:
    - user query
    - fully-qualified symbol name
    """

    query_tokens = set(tokenize(query))

    symbol_tokens = set(tokenize(fqn))

    overlap = query_tokens.intersection(symbol_tokens)

    return len(overlap) * 0.8

# =========================================================
# Base Graph Node Scoring
# =========================================================


def score_node(
    graph: Graph,
    fqn: str,
    depth: int,
    query: str,
) -> float:
    """
    Scores a graph node during traversal.

    Used primarily during:
    - graph expansion
    - propagation
    - traversal prioritization
    """

    if fqn not in graph.nodes:
        return 0.0

    score = 0.0

    # -----------------------------------------------------
    # Node Type Weight
    # -----------------------------------------------------

    node_type = graph.get_node_type(fqn)
    score += TYPE_WEIGHTS.get(
        node_type,
        0.5,
    )

    # -----------------------------------------------------
    # Connectivity Weight
    #
    # LOG-scaled to prevent:
    # - utility domination
    # - framework hubs
    # - graph gravity wells
    # -----------------------------------------------------

    connectivity = graph.compute_weighted_connectivity(fqn)

    connectivity_score = math.log1p(connectivity)

    score += connectivity_score * CONNECTIVITY_WEIGHT

    # -----------------------------------------------------
    # Query Overlap
    # -----------------------------------------------------

    score += compute_query_overlap(
        query=query,
        fqn=fqn,
    )
    # -----------------------------------------------------
    # Operation-aware anchoring
    # -----------------------------------------------------

    score += compute_operation_match_score(
        query=query,
        fqn=fqn,
    )

    # -----------------------------------------------------
    # Depth Penalty
    #
    # Penalize distant traversal nodes
    # -----------------------------------------------------

    score -= depth * DEPTH_PENALTY

    return round(score, 4)


# =========================================================
# Expanded Context Ranking
# =========================================================


def rank_expansion_results(
    expanded_nodes,
    graph,
    query,
):
    """
    Final ranking for graph-expanded retrieval context.

    Combines:
    - propagated relevance
    - traversal locality
    - hub suppression
    - lexical grounding
    """

    ranked = []

    for node in expanded_nodes:
        score = 0.0

        # -------------------------------------------------
        # Propagation Score
        # -------------------------------------------------

        score += node["propagated_score"] * PROPAGATION_WEIGHT

        # -------------------------------------------------
        # Locality / Proximity Boost
        # -------------------------------------------------

        if node["depth"] == 0:
            score += PROXIMITY_DEPTH_0_BOOST

        elif node["depth"] == 1:
            score += PROXIMITY_DEPTH_1_BOOST

        # -------------------------------------------------
        # Connectivity Bonus
        #
        # LOG-scaled hub suppression
        # -------------------------------------------------

        degree = node["degree"]

        connectivity_bonus = math.log1p(degree)

        score += min(connectivity_bonus / 4, 0.35)

        # -------------------------------------------------
        # Query Overlap Boost
        #
        # Re-anchor graph expansion
        # to user intent
        # -------------------------------------------------

        score += compute_query_overlap(
            query=query,
            fqn=node["fqn"],
        )
        # -------------------------------------------------
        # Operation-aware specificity boost
        # -------------------------------------------------

        score += compute_operation_match_score(
            query=query,
            fqn=node["fqn"],
        )

        ranked.append(
            {
                **node,
                "score": round(score, 4),
            }
        )

    # -----------------------------------------------------
    # Final Sort
    # -----------------------------------------------------

    ranked.sort(
        key=lambda x: x["score"],
        reverse=True,
    )

    return ranked
