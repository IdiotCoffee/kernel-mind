from kernel_mind.retrieval.expand import expand_context
from kernel_mind.retrieval.rank import rank_expansion_results


def complete_callees(
    results: list[dict],
    runtime,
    anchor_count: int = 5,
    per_anchor: int = 3,
    max_added: int = 6,
) -> list[dict]:
    """
    Pull in direct callees of the top-ranked results that ranking dropped.

    Answers to "how does X work" / "trace X" questions need the functions
    X calls, but those callees often share no vocabulary with the question
    and lose out in ranking. If an anchor's callee is an indexed symbol and
    is not already in the results, append it with a score just below the
    weakest result so it never displaces ranked evidence.
    """

    if not results:
        return results

    graph = getattr(runtime, "graph", None)
    chunk_lookup = runtime.chunk_lookup
    if graph is None:
        return results

    present = {item["fqn"] for item in results}
    floor = min(
        float(item.get("final_score", item.get("score", 0))) for item in results
    )

    added: list[dict] = []

    for anchor in results[:anchor_count]:
        if len(added) >= max_added:
            break

        edges = sorted(
            graph.get_calls(anchor["fqn"]),
            key=lambda edge: edge.get("weight", 1.0),
            reverse=True,
        )

        taken = 0
        for edge in edges:
            if taken >= per_anchor or len(added) >= max_added:
                break

            target = edge["target"]
            chunk = chunk_lookup.get(target)
            if target in present or chunk is None or chunk.type == "class":
                continue

            present.add(target)
            taken += 1
            score = round(floor - 0.001 * len(added) - 0.001, 4)
            added.append(
                {
                    "fqn": target,
                    "type": chunk.type,
                    "depth": anchor.get("depth", 0) + 1,
                    "score": score,
                    "final_score": score,
                    "completion": True,
                    "completed_from": anchor["fqn"],
                }
            )

    return results + added


def retrieve_context(
    query: str,
    runtime,
    retrieval_top_k: int = 5,
    expansion_depth: int = 2,
    expansion_nodes: int = 25,
    final_top_k: int = 15,
    callee_completion: bool = True,
    use_bm25: bool = True,
    use_cross_encoder: bool = True,
):
    """
    Full retrieval pipeline.

    query
      → hybrid retrieval
      → graph expansion
      → graph-aware ranking
      → cross-encoder reranking
      → callee completion
    """

    retrieval_results = runtime.hybrid_retriever.search(
        query=query,
        top_k=retrieval_top_k,
        use_bm25=use_bm25,
    )

    expanded = expand_context(
        seed_results=retrieval_results,
        graph=runtime.graph,
        query=query,
        max_depth=expansion_depth,
        max_nodes=expansion_nodes,
    )

    ranked = rank_expansion_results(
        expanded_nodes=expanded,
        graph=runtime.graph,
        query=query,
    )

    if use_cross_encoder:
        reranked = runtime.reranker.rerank(
            query=query,
            candidates=ranked[:30],
            chunk_lookup=runtime.chunk_lookup,
            top_k=final_top_k,
        )
    else:
        reranked = ranked[:final_top_k]

    if callee_completion:
        reranked = complete_callees(reranked, runtime)

    return reranked
