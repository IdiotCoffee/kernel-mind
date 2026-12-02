from types import SimpleNamespace

from kernel_mind.generation.context_builder import build_context


def _chunk(fqn, code):
    return SimpleNamespace(
        fqn=fqn,
        type="function",
        file_path=f"{fqn}.py",
        start_line=1,
        end_line=4,
        module=fqn.rsplit(".", 1)[0],
        parent_fqn=None,
        calls=[],
        imports={},
        docstring=None,
        code=code,
    )


def test_context_keeps_high_relevance_deeper_evidence_first():
    shallow = _chunk("pkg.root", "low relevance")
    downstream = _chunk("pkg.root.reduce", "high relevance implementation")
    runtime = SimpleNamespace(
        chunk_lookup={shallow.fqn: shallow, downstream.fqn: downstream}
    )
    results = [
        {"fqn": shallow.fqn, "depth": 0, "final_score": 0.2},
        {"fqn": downstream.fqn, "depth": 2, "final_score": 0.9},
    ]

    context = build_context(results, runtime, max_chars=500)

    assert context.index("high relevance implementation") < context.index("low relevance")
