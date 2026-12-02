from kernel_mind.routing.modes import QueryMode

# Threshold constants
WORKFLOW_OVERLAP_THRESHOLD = 1.0
WORKFLOW_DEPTH_THRESHOLD = 1
WORKFLOW_SCORE_THRESHOLD = 1.0
WORKFLOW_HIGH_SCORE_THRESHOLD = 2.5


def workflow_filter(results, query=None):
    """
    Filter workflow evidence aggressively.

    Goal:
    preserve causal chains
    suppress neighboring auth workflows.
    """

    filtered = []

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

    for item in results:
        fqn = item["fqn"].lower()

        matching_noise = next((p for p in noisy_patterns if p in fqn), None)
        if matching_noise:
            noise_tokens = set(matching_noise.split("_"))
            if not query_tokens.intersection(noise_tokens):
                continue

        depth = item.get("depth", 0)

        overlap = item.get("overlap")
        if overlap is None and query_tokens:
            symbol_tokens = set(re.findall(r"[a-z0-9]+", fqn))
            overlap = 0.8 * len(query_tokens.intersection(symbol_tokens))
        overlap = overlap or 0

        score = item.get(
            "final_score",
            item.get("score", 0),
        )

        keep = (
            overlap >= WORKFLOW_OVERLAP_THRESHOLD
            or (depth <= WORKFLOW_DEPTH_THRESHOLD and score >= WORKFLOW_SCORE_THRESHOLD)
            or score >= WORKFLOW_HIGH_SCORE_THRESHOLD
        )

        if keep:
            filtered.append(item)

    return filtered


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

        if evaluation_mode:
            section = _build_evaluation_section(chunk, item)
        else:
            section = _build_interactive_section(chunk, item)

        text = "\n\n" + ("-" * 80) + "\n\n" + "\n\n".join(section)

        if total_chars + len(text) > max_chars:
            continue

        sections.append(text)
        total_chars += len(text)

    return "\n".join(sections)
