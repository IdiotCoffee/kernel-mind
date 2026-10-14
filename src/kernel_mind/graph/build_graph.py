
from kernel_mind.db.models import (
    CodeChunk,
    Graph,
    GraphEdge,
)
from kernel_mind.graph.resolve_calls import (
    resolve_all_calls,
)

# =====================================================
# Edge Weighting
# =====================================================


def classify_edge(call: str):

    edge_weight = 1.0

    edge_type = "call"

    lowered = call.lower()

    # -------------------------------------------------
    # Weak framework / utility patterns
    # -------------------------------------------------

    weak_patterns = [
        "print",
        "logger",
        "logging",
        "json",
        "datetime",
        "typing",
        "pydantic",
        "fastapi",
        "sqlalchemy",
    ]

    for pattern in weak_patterns:
        if pattern in lowered:
            edge_weight = 0.2

            edge_type = "framework"

            break

    # -------------------------------------------------
    # Strong semantic patterns
    # -------------------------------------------------

    strong_patterns = [
        "token",
        "auth",
        "jwt",
        "password",
        "security",
        "login",
        "user",
    ]

    for pattern in strong_patterns:
        if pattern in lowered:
            edge_weight = 1.5

            edge_type = "semantic"

            break

    return edge_type, edge_weight


# =====================================================
# Graph Builder
# =====================================================


def build_graph(
    chunks: list[CodeChunk],
) -> Graph:

    # -------------------------------------------------
    # Resolve Calls FIRST
    # -------------------------------------------------

    print("\nResolving calls...\n")

    chunks = resolve_all_calls(chunks)

    # -------------------------------------------------
    # Build Graph
    # -------------------------------------------------

    graph = Graph()

    # -------------------------------------------------
    # PASS 1 — Build nodes with weighted calls
    # -------------------------------------------------

    for chunk in chunks:
        weighted_calls = []

        for call in chunk.calls:
            # Skip unresolved externals that aren't graph nodes yet — they still
            # get added by NetworkX as dangling nodes; keep only resolved-looking
            # targets or same-repo symbols. Self-edges are never useful here.
            if call == chunk.fqn:
                continue

            edge_type, edge_weight = classify_edge(call)

            weighted_calls.append(
                GraphEdge(
                    target=call,
                    edge_type=edge_type,
                    weight=edge_weight,
                )
            )

        graph.add_node_from_chunk(chunk, weighted_calls)

    # -------------------------------------------------
    # Connectivity Stats
    # -------------------------------------------------

    connected_nodes = 0
    total_edges = 0

    for fqn in graph.nodes:
        edge_count = graph.get_degree(fqn)
        if edge_count > 0:
            connected_nodes += 1
            total_edges += edge_count

    print("\nGRAPH STATS\n")

    print(f"Total nodes: {len(graph.nodes)}")
    print(f"Connected nodes: {connected_nodes}")
    print(f"Total edges: {total_edges}")
    print()

    return graph
