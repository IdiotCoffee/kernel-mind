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

    section.extend(_constants_section(chunk))

    code_limit = 500
    code = chunk.code[:code_limit]
    if len(chunk.code) > code_limit:
        code += f"\n...[truncated; {len(chunk.code) - code_limit} characters omitted]"
    section.append(f"CODE:\n{code}")

    return section


def _class_outline(code: str) -> str:
    """
    Signature-level view of a class: header, class attributes, decorators
    and method signatures, without method bodies.
    """
    lines = code.splitlines()
    if not lines:
        return code

    outline = []
    index = 0
    # Class header (may span lines for long base lists).
    while index < len(lines):
        outline.append(lines[index])
        if lines[index].rstrip().endswith(":"):
            index += 1
            break
        index += 1

    body = [line for line in lines[index:] if line.strip()]
    if not body:
        return "\n".join(outline)
    indent = len(body[0]) - len(body[0].lstrip())

    in_signature = False
    for line in lines[index:]:
        stripped = line.strip()
        if not stripped:
            continue
        line_indent = len(line) - len(line.lstrip())
        if in_signature:
            outline.append(line)
            in_signature = not stripped.endswith(":")
            continue
        if line_indent != indent:
            continue
        if stripped.startswith(("def ", "async def ")):
            outline.append(line)
            in_signature = not stripped.endswith(":")
        elif stripped.startswith("@") or (
            "=" in stripped and not stripped.startswith(("#", "return", "if ", "for "))
        ):
            outline.append(line)

    return "\n".join(outline)


def _constants_section(chunk):
    constants = getattr(chunk, "constants", None) or {}
    if not constants:
        return []
    return ["CONSTANTS:\n" + "\n".join(constants.values())]


def _provenance(item):
    """Why this symbol is in context: ranked, completed callee, or requested."""
    if item.get("completion"):
        return [f"INCLUDED_AS:\ndirect callee of {item.get('completed_from')}"]
    if item.get("requested"):
        return ["INCLUDED_AS:\nrequested to fill an evidence gap"]
    if "final_score" in item:
        return [f"RETRIEVAL_SCORE:\n{round(item['final_score'], 4)}"]
    return []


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

    section.extend(_provenance(item))
    section.extend(_constants_section(chunk))

    if item.get("outline_only"):
        # The class's methods are already in context as their own sections;
        # repeating their bodies here would only spend budget.
        shown = ", ".join(item["outline_only"])
        section.append(
            f"CODE (outline; full bodies shown separately for: {shown}):\n"
            + _class_outline(chunk.code)
        )
        return section

    # Supplementary symbols get a smaller code window so they cannot crowd
    # out ranked evidence from the context budget.
    code_limit = 2500 if item.get("completion") else 8500
    code = chunk.code[:code_limit]
    if len(chunk.code) > code_limit:
        code += f"\n...[truncated; {len(chunk.code) - code_limit} characters omitted]"
    section.append(f"CODE:\n{code}")

    return section


# ~25k tokens. The old 30k-char budget (~7.5k tokens) dropped the largest,
# often most relevant, chunks once a handful of results were in.
DEFAULT_MAX_CONTEXT_CHARS = 100_000


def build_context(
    results,
    runtime,
    mode=None,
    max_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
    evaluation_mode: bool = False,
    query: str | None = None,
):
    """Build the repository evidence context string (see build_context_with_sources)."""
    context, _ = build_context_with_sources(
        results,
        runtime,
        mode=mode,
        max_chars=max_chars,
        evaluation_mode=evaluation_mode,
        query=query,
    )
    return context


def build_context_with_sources(
    results,
    runtime,
    mode=None,
    max_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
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

    # Symbols the generator explicitly requested claim budget first (they
    # were judged necessary); everything else fills the rest by rank. The
    # emitted order still follows rank.
    budget_order = [item for item in results if item.get("requested")]
    budget_order += [item for item in results if not item.get("requested")]
    rank_position = {id(item): index for index, item in enumerate(results)}

    # Classes whose methods are also in context are rendered as outlines.
    methods_by_class: dict[str, list[str]] = {}
    for item in results:
        member = runtime.chunk_lookup.get(item["fqn"])
        parent = getattr(member, "parent_fqn", None) if member else None
        if parent:
            methods_by_class.setdefault(parent, []).append(member.name)

    sections = []
    total_chars = 0
    seen = set()

    for item in budget_order:
        chunk = runtime.chunk_lookup.get(item["fqn"])

        if not chunk or chunk.fqn in seen:
            continue

        seen.add(chunk.fqn)

        context_item = dict(item)
        graph = getattr(runtime, "graph", None)
        if not evaluation_mode and graph is not None:
            context_item["graph_calls"] = graph.get_calls(chunk.fqn)
            context_item["graph_called_by"] = graph.get_called_by(chunk.fqn)
        if chunk.type == "class" and methods_by_class.get(chunk.fqn):
            context_item["outline_only"] = methods_by_class[chunk.fqn]

        if evaluation_mode:
            section = _build_evaluation_section(chunk, item)
        else:
            section = _build_interactive_section(chunk, context_item)

        text = "\n\n" + ("-" * 80) + "\n\n" + "\n\n".join(section)

        if total_chars + len(text) > max_chars:
            continue

        sections.append((rank_position[id(item)], chunk.fqn, text))
        total_chars += len(text)

    sections.sort(key=lambda entry: entry[0])

    context = "\n".join(text for _, _, text in sections)
    included = [fqn for _, fqn, _ in sections]

    return context, included
