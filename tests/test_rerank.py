from types import SimpleNamespace

from kernel_mind.retrieval.rerank import CrossEncoderReranker


def test_build_pair_keeps_short_code_and_docstring():
    reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)
    chunk = SimpleNamespace(
        fqn="pkg.calculate",
        type="function",
        docstring="Calculates the requested value.",
        code="def calculate():\n    return 42",
    )

    query, evidence = reranker.build_pair("calculate value", chunk)

    assert query == "calculate value"
    assert "Calculates the requested value." in evidence
    assert chunk.code in evidence


def test_build_pair_includes_code_from_both_ends_of_long_function():
    reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)
    code = "START_MARKER\n" + ("x" * 1600) + "\nTAIL_MARKER"
    chunk = SimpleNamespace(
        fqn="pkg.long_function",
        type="function",
        docstring="",
        code=code,
    )

    _, evidence = reranker.build_pair("find the tail operation", chunk)

    assert "START_MARKER" in evidence
    assert "TAIL_MARKER" in evidence
    assert "middle omitted for reranking" in evidence
    assert len(evidence) < 1300
