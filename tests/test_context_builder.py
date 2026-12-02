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


def test_interactive_context_keeps_complete_medium_sized_function():
    chunk = _chunk("pkg.pipeline", "def pipeline():\n" + "x = 1\n" * 700)
    runtime = SimpleNamespace(chunk_lookup={chunk.fqn: chunk})

    context = build_context(
        [{"fqn": chunk.fqn, "depth": 0, "final_score": 1.0}], runtime
    )

    assert "x = 1\n" * 700 in context
    assert "truncated" not in context


def test_oversized_section_does_not_block_later_fitting_context():
    large = _chunk("pkg.large", "z" * 9000)
    small = _chunk("pkg.small", "useful later evidence")
    runtime = SimpleNamespace(chunk_lookup={large.fqn: large, small.fqn: small})
    results = [
        {"fqn": large.fqn, "depth": 0, "final_score": 1.0},
        {"fqn": small.fqn, "depth": 1, "final_score": 0.8},
    ]

    context = build_context(results, runtime, max_chars=1000)

    assert "useful later evidence" in context
