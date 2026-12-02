"""Context budget, class outlines and module-constant attachment."""

from types import SimpleNamespace

from kernel_mind.generation.context_builder import (
    build_context_with_sources,
)
from kernel_mind.utils.tui_helpers import load_chunks


def _chunk(fqn, code, chunk_type="function", parent=None, constants=None):
    return SimpleNamespace(
        fqn=fqn,
        name=fqn.rsplit(".", 1)[-1],
        type=chunk_type,
        file_path="pkg/mod.py",
        start_line=1,
        end_line=len(code.splitlines()),
        module="pkg.mod",
        parent_fqn=parent,
        calls=[],
        imports={},
        docstring="",
        code=code,
        constants=constants or {},
    )


CLASS_CODE = '''class Reranker(Base):
    LIMIT = 900

    def __init__(self, model):
        self.model = model
        self.cache = {}

    @staticmethod
    def build_pair(query, chunk):
        text = chunk.code
        return [query, text]

    def rerank(self, query, candidates):
        scores = self.model.predict(candidates)
        return sorted(scores)
'''


def _class_and_methods():
    cls = _chunk("pkg.mod.Reranker", CLASS_CODE, chunk_type="class")
    cls.start_line = 10
    rerank = _chunk(
        "pkg.mod.Reranker.rerank",
        "def rerank(self, query, candidates):\n"
        "        scores = self.model.predict(candidates)\n"
        "        return sorted(scores)",
        chunk_type="method",
        parent="pkg.mod.Reranker",
    )
    rerank.start_line, rerank.end_line = 22, 24
    return cls, rerank


def test_only_methods_shown_separately_are_elided_from_their_class():
    cls, rerank = _class_and_methods()
    runtime = SimpleNamespace(chunk_lookup={cls.fqn: cls, rerank.fqn: rerank})

    context, _ = build_context_with_sources(
        [{"fqn": cls.fqn, "score": 1.0}, {"fqn": rerank.fqn, "score": 0.5}], runtime
    )
    class_section = context.split("SYMBOL:\npkg.mod.Reranker.rerank")[0]

    assert "def rerank(self, query, candidates):" in class_section
    assert "body shown separately as pkg.mod.Reranker.rerank" in class_section
    assert "self.model.predict" not in class_section
    # Methods not shown elsewhere keep their bodies.
    assert "return [query, text]" in class_section
    assert "self.cache = {}" in class_section


def test_class_alone_keeps_full_code():
    cls, rerank = _class_and_methods()
    runtime = SimpleNamespace(chunk_lookup={cls.fqn: cls, rerank.fqn: rerank})

    context, _ = build_context_with_sources([{"fqn": cls.fqn, "score": 1.0}], runtime)

    assert "self.model.predict" in context


def test_included_lists_only_sections_that_fit_the_budget():
    big = _chunk("pkg.mod.big", "x" * 5000)
    small = _chunk("pkg.mod.small", "y = 1")
    runtime = SimpleNamespace(chunk_lookup={big.fqn: big, small.fqn: small})

    context, included = build_context_with_sources(
        [{"fqn": big.fqn, "score": 1.0}, {"fqn": small.fqn, "score": 0.5}],
        runtime,
        max_chars=2000,
    )

    assert included == ["pkg.mod.small"]
    assert "pkg.mod.big" not in context


def test_constants_are_rendered_in_context():
    fn = _chunk(
        "pkg.mod.excerpt",
        "def excerpt(code):\n    return code[:LIMIT]",
        constants={"LIMIT": "LIMIT = 900"},
    )
    runtime = SimpleNamespace(chunk_lookup={fn.fqn: fn})

    context, _ = build_context_with_sources([{"fqn": fn.fqn, "score": 1.0}], runtime)

    assert "CONSTANTS:\nLIMIT = 900" in context


def test_local_and_imported_constants_attach_in_src_layout(tmp_path):
    package = tmp_path / "src" / "pkg"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "tuning.py").write_text("WEIGHT = 2.0\nUNUSED = 5\n")
    (package / "rank.py").write_text(
        "from pkg.tuning import WEIGHT\n"
        "\n"
        "EDGE = 900 // 2\n"
        "VERY_LONG = [\n    1,\n    2,\n    3,\n    4,\n]\n"
        "\n"
        "def score(x):\n"
        "    return x * WEIGHT + EDGE + len(VERY_LONG)\n"
    )

    chunks = {chunk.name: chunk for chunk in load_chunks(str(tmp_path))}
    constants = chunks["score"].constants

    assert constants["EDGE"] == "EDGE = 900 // 2"
    assert constants["WEIGHT"].startswith("WEIGHT = 2.0")
    assert "from pkg.tuning" in constants["WEIGHT"]
    assert "VERY_LONG" not in constants
    assert "UNUSED" not in constants
