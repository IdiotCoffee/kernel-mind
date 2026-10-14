"""Build repository evidence traces for visualization."""

from __future__ import annotations

from typing import Any


def _score(item: dict) -> float:
    return float(item.get("final_score", item.get("score", 0)) or 0)


def build_reasoning_trace(
    results: list[dict],
    graph=None,
    chunk_lookup: dict | None = None,
    top_n: int = 12,
    max_bridge: int = 6,
) -> dict[str, Any]:
    """
    Build an evidence trace for the UI.

    Returns:
        {
          "nodes": [...],
          "edges": [...],   # real call edges only
          "isolates": [...] # high-score nodes with no edge in this subgraph
        }

    Strategy:
    1. Take top overall retrieval hits (not fake complete-bipartite layers).
    2. Prefer a connected subgraph around the best seed using real call edges
       among result nodes (and light bridging through other result nodes).
    3. Surface remaining high-score hits as isolates instead of floating
       disconnected graph nodes.
    """
    if not results:
        return {"nodes": [], "edges": [], "isolates": []}

    ranked = sorted(results, key=_score, reverse=True)
    by_fqn = {item["fqn"]: item for item in ranked}
    result_fqns = set(by_fqn)

    seed = ranked[0]["fqn"]
    selected: set[str] = {seed}

    # Grow along real graph edges, staying inside retrieval results when possible.
    if graph is not None:
        frontier = [seed]
        while frontier and len(selected) < top_n:
            current = frontier.pop(0)
            neighbors = []
            for edge in graph.get_calls(current):
                neighbors.append(edge["target"])
            for edge in graph.get_called_by(current):
                # get_called_by returns {"target": source_fqn, ...}
                neighbors.append(edge["target"])

            # Prefer neighbors that are also retrieval hits
            neighbors = sorted(
                set(neighbors),
                key=lambda fqn: _score(by_fqn[fqn]) if fqn in by_fqn else -1,
                reverse=True,
            )

            for nb in neighbors:
                if nb in selected:
                    continue
                if nb in result_fqns or (
                    len(selected) < top_n
                    and max_bridge > 0
                    and nb in graph.nodes
                ):
                    # allow limited bridges outside top hits if they connect hits
                    if nb not in result_fqns:
                        # only bridge if it connects two selected/result nodes
                        outs = {e["target"] for e in graph.get_calls(nb)}
                        ins = {e["target"] for e in graph.get_called_by(nb)}
                        if not ((outs | ins) & (selected | result_fqns)):
                            continue
                        max_bridge -= 1
                    selected.add(nb)
                    frontier.append(nb)
                    if len(selected) >= top_n:
                        break

    # Fill remaining slots with top retrieval hits
    for item in ranked:
        if len(selected) >= top_n:
            break
        selected.add(item["fqn"])

    def enrich(fqn: str) -> dict:
        item = by_fqn.get(fqn, {})
        chunk = chunk_lookup.get(fqn) if chunk_lookup else None
        return {
            "fqn": fqn,
            "depth": item.get("depth", 0),
            "score": round(_score(item), 4) if item else 0.0,
            "type": (chunk.type if chunk else item.get("type")) or "function",
            "file": chunk.file_path if chunk else item.get("file"),
            "start_line": chunk.start_line if chunk else None,
            "end_line": chunk.end_line if chunk else None,
            "code": (chunk.code[:1200] if chunk and chunk.code else None),
        }

    edges: list[dict] = []
    edge_seen: set[tuple[str, str]] = set()
    if graph is not None:
        for fqn in selected:
            for call in graph.get_calls(fqn):
                target = call["target"]
                if target not in selected or target == fqn:
                    continue
                key = (fqn, target)
                if key in edge_seen:
                    continue
                edge_seen.add(key)
                edges.append(
                    {
                        "source": fqn,
                        "target": target,
                        "edge_type": call.get("edge_type", "call"),
                    }
                )

    connected = set()
    for e in edges:
        connected.add(e["source"])
        connected.add(e["target"])

    # Keep seed even if isolated
    connected.add(seed)

    nodes = [enrich(fqn) for fqn in selected if fqn in connected]
    isolates = [enrich(fqn) for fqn in selected if fqn not in connected]

    # Sort for stable UI
    nodes.sort(key=lambda n: (-n["score"], n["fqn"]))
    isolates.sort(key=lambda n: (-n["score"], n["fqn"]))

    return {"nodes": nodes, "edges": edges, "isolates": isolates}
