from typing import List, Set

from db.models import Graph


def traverse_callers(
    start_fqn: str,
    graph: Graph,
    max_depth: int = 5,
) -> List[dict]:

    visited: Set[str] = set()

    results: List[dict] = []

    def dfs(
        current_fqn: str,
        depth: int,
        path: List[str],
    ):

        if depth > max_depth:
            return

        if current_fqn in visited:
            return

        visited.add(current_fqn)

        if current_fqn not in graph.nodes:
            return

        current_path = path + [current_fqn]

        results.append(
            {
                "fqn": current_fqn,
                "depth": depth,
                "path": current_path,
                "type": graph.get_node_type(current_fqn),
            }
        )
        for edge in graph.get_called_by(current_fqn):
            dfs(
                current_fqn=edge["target"],
                depth=depth + 1,
                path=current_path,
            )

    dfs(
        current_fqn=start_fqn,
        depth=0,
        path=[],
    )

    return results
