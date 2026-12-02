from kernel_mind.routing.modes import QueryMode


def workflow_filter(results, query=None):
    """Drop only explicitly unrelated workflow-name matches.

    Results have already been ranked and reranked. A second numeric score
    threshold here can discard useful deeper call-chain evidence.
    """
    noisy_patterns = [
        "recover_password",
        "reset_password",
        "send_email",
        "email",
        "delete_user",
        "delete_item",
        "test_email",
    ]

    query_tokens = set()
    if query:
        import re

        query_tokens = set(re.findall(r"[a-z0-9]+", query.lower()))

    filtered = []
    for item in results:
        fqn = item["fqn"].lower()
        matching_noise = next((pattern for pattern in noisy_patterns if pattern in fqn), None)
        if matching_noise:
            noise_tokens = set(matching_noise.split("_"))
            if not query_tokens.intersection(noise_tokens):
                continue
        filtered.append(item)

    return filtered


def _format_graph_edges(edges):
    lines = []
    for edge in edges[:8]:
        target = edge.get("target")
        if not target:
            continue
        edge_type = edge.get("edge_type", "call")
        weight = edge.get("weight")
        suffix = f", weight={weight:g}" if isinstance(weight, (int, float)) else ""
        lines.append(f"{target} [{edge_type}{suffix}]")
    return lines


def _build_evaluation_section(chunk, item):
    """Build section for evaluation mode."""
    section = []
    section.append(f"SYMBOL:\n{chunk.fqn}")
    section.append(f"TYPE:\n{chunk.type}")
    section.append(f"FILE:\n{chunk.file_path}")

    if "depth" in item:
        section.append(f"DEPTH:\n{item['depth']}")

    code_limit = 500
    code = chunk.code[:code_limit]
    if len(chunk.code) > code_limit:
        code += f"\n...[truncated; {len(chunk.code) - code_limit} characters omitted]"
    section.append(f"CODE:\n{code}")

    return section


def _build_interactive_section(chunk, item):
    """Build section for normal interactive mode."""
    section = []
    section.append(f"SYMBOL:\n{chunk.fqn}")
    section.append(f"TYPE:\n{chunk.type}")
    section.append(f"FILE:\n{chunk.file_path}")

    section.append(f"LINES:\n{chunk.start_line}-{chunk.end_line}")
    section.append(f"MODULE:\n{chunk.module}")

    if chunk.parent_fqn:
        section.append(f"PARENT:\n{chunk.parent_fqn}")

    if chunk.calls:
        calls_preview = "\n".join(chunk.calls[:8])
        section.append(f"CALLS:\n{calls_preview}")

    if chunk.imports:
        imports_preview = "\n".join(
            [f"{k} -> {v}" for k, v in list(chunk.imports.items())[:8]]
        )
        section.append(f"IMPORTS:\n{imports_preview}")

    if chunk.docstring:
        section.append(f"DOCSTRING:\n{chunk.docstring[:300]}")

    if "depth" in item:
        section.append(f"GRAPH_DEPTH:\n{item['depth']}")

    if item.get("graph_calls"):
        graph_calls = _format_graph_edges(item["graph_calls"])
        if graph_calls:
            section.append("GRAPH_CALLS:\n" + "\n".join(graph_calls))

    if item.get("graph_called_by"):
        graph_called_by = _format_graph_edges(item["graph_called_by"])
        if graph_called_by:
            section.append("GRAPH_CALLED_BY:\n" + "\n".join(graph_called_by))

    if "final_score" in item:
        section.append(f"RETRIEVAL_SCORE:\n{round(item['final_score'], 4)}")

    code_limit = 8500
    code = chunk.code[:code_limit]
    if len(chunk.code) > code_limit:
        code += f"\n...[truncated; {len(chunk.code) - code_limit} characters omitted]"
    section.append(f"CODE:\n{code}")

    return section


def build_context(
    results,
    runtime,
    mode=None,
    max_chars: int = 30000,
    evaluation_mode: bool = False,
    query: str | None = None,
):
    """
    Build structured repository evidence context.

    evaluation_mode=True:
    - shorter contexts
    - less metadata
    - smaller code windows
    - RAGAS-friendly compression
    """

    if evaluation_mode:
        max_chars = 5000

    if mode == QueryMode.WORKFLOW:
        results = workflow_filter(results, query=query)

    results = sorted(
        results,
        key=lambda x: (
            -x.get("final_score", x.get("score", 0)),
            x.get("depth", 0),
        ),
    )

    sections = []
    total_chars = 0
    seen = set()

    for item in results:
        chunk = runtime.chunk_lookup.get(item["fqn"])

        if not chunk or chunk.fqn in seen:
            continue

        seen.add(chunk.fqn)

        context_item = item
        graph = getattr(runtime, "graph", None)
        if not evaluation_mode and graph is not None:
            context_item = dict(item)
            context_item["graph_calls"] = graph.get_calls(chunk.fqn)
            context_item["graph_called_by"] = graph.get_called_by(chunk.fqn)

        if evaluation_mode:
            section = _build_evaluation_section(chunk, item)
        else:
            section = _build_interactive_section(chunk, context_item)

        text = "\n\n" + ("-" * 80) + "\n\n" + "\n\n".join(section)

        if total_chars + len(text) > max_chars:
            continue

        sections.append(text)
        total_chars += len(text)

    return "\n".join(sections)
