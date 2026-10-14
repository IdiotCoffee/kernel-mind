
from kernel_mind.db.models import GraphNode


def traverse_call_graph(
    start_fqn: str, graph: dict[str, GraphNode], max_depth: int = 5
) -> list[dict]:
    """
    Traverse a call graph using DFS.

    Returns:
        [
            {
                "fqn": str,
                "depth": int,
                "path": List[str]
            }
        ]
    """

    visited: set[str] = set()

    results: list[dict] = []

    def dfs(current_fqn: str, depth: int, path: list[str]):

        if depth > max_depth:
            return

        if current_fqn in visited:
            return

        visited.add(current_fqn)

        node = graph.get(current_fqn)

        if not node:
            return

        current_path = path + [current_fqn]

        results.append(
            {
                "fqn": current_fqn,
                "depth": depth,
                "path": current_path,
                "type": node.node_type,
            }
        )

        for edge in node.calls:
            dfs(current_fqn=edge.target, depth=depth + 1, path=current_path)

    dfs(current_fqn=start_fqn, depth=0, path=[])

    return results
