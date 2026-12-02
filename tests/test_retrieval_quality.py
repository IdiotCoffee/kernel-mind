"""Unit tests for stemming, bounded overlap, callee completion and evidence gaps."""

from types import SimpleNamespace

import networkx as nx

from kernel_mind.generation.context_builder import build_context
from kernel_mind.generation.evidence_gaps import fill_evidence_gaps
from kernel_mind.retrieval.hybrid import HybridRetriever
from kernel_mind.retrieval.pipeline import complete_callees
from kernel_mind.retrieval.rank import compute_query_overlap
from kernel_mind.retrieval.tokenizer import match_tokenize, stem_token
from kernel_mind.routing.modes import QueryMode

# ---------------------------------------------------------------------------
# Stemming
# ---------------------------------------------------------------------------


def test_question_words_stem_to_symbol_names():
    pairs = [
        ("reranking", "rerank"),
        ("reranker", "rerank"),
        ("expansion", "expand"),
        ("building", "build"),
        ("generation", "generate"),
        ("generator", "generate"),
        ("retrieval", "retrieve"),
        ("embedding", "embed"),
        ("queries", "query"),
    ]
    for word, symbol in pairs:
        assert stem_token(word) == stem_token(symbol), (word, symbol)


def test_stemming_leaves_short_and_protected_words():
    assert stem_token("class") == "class"
    assert stem_token("status") == "status"
    assert stem_token("user") == "user"
    assert stem_token("api") == "api"


def test_match_tokenize_drops_stopwords_and_punctuation():
    tokens = match_tokenize("Which files handle each step?")
    assert "the" not in tokens
    assert "step" in tokens


# ---------------------------------------------------------------------------
# Bounded overlap and hybrid blend
# ---------------------------------------------------------------------------


def test_query_overlap_is_bounded_and_stemmed():
    query = "trace context building and answer generation"
    assert compute_query_overlap(query, "pkg.context_builder.build_context") > 0
    assert 0.0 <= compute_query_overlap(query, "a.b.c") <= 1.0
    many = "context build answer generation trace"
    assert compute_query_overlap(many, "context.build.answer.generation.trace") == 1.0


def test_hybrid_blend_lets_semantic_rank_compete_with_name_overlap():
    retriever = HybridRetriever.__new__(HybridRetriever)
    strong_semantic = SimpleNamespace(fqn="pkg.handlers.process")
    name_match = SimpleNamespace(fqn="pkg.rerank.rerank_helper")
    candidates = [
        {"fqn": strong_semantic.fqn, "chunk": strong_semantic, "score": 2 / 61},
        {"fqn": name_match.fqn, "chunk": name_match, "score": 1 / 75},
    ]

    ranked = retriever.rerank_by_query_alignment("how does reranking work", candidates)

    # Top RRF hit normalizes to 1.0 -> 0.7; one-token name match gets
    # 0.7 * (61/75*0.5) + 0.3 * (1/3) ~= 0.38. Semantic signal wins.
    assert ranked[0]["fqn"] == strong_semantic.fqn


# ---------------------------------------------------------------------------
# Fixtures for graph-dependent steps
# ---------------------------------------------------------------------------


class _Graph(nx.DiGraph):
    def get_calls(self, fqn):
        return [{"target": t, "weight": d.get("weight", 1.0)} for _, t, d in self.out_edges(fqn, data=True)]

    def get_called_by(self, fqn):
        return [{"target": s, "weight": d.get("weight", 1.0)} for s, _, d in self.in_edges(fqn, data=True)]


def _chunk(fqn, code="def f():\n    pass", chunk_type="function"):
    return SimpleNamespace(
        fqn=fqn,
        type=chunk_type,
        file_path=f"{fqn.split('.')[0]}.py",
        start_line=1,
        end_line=2,
        module=fqn.rsplit(".", 1)[0],
        parent_fqn=None,
        calls=[],
        imports={},
        docstring="",
        code=code,
    )


def _runtime(edges, extra=()):
    graph = _Graph()
    graph.add_edges_from(edges)
    names = set(graph.nodes) | set(extra)
    return SimpleNamespace(graph=graph, chunk_lookup={n: _chunk(n) for n in names})


# ---------------------------------------------------------------------------
# Callee completion
# ---------------------------------------------------------------------------


def test_complete_callees_appends_missing_callees_below_ranked_results():
    runtime = _runtime([("a.generate", "a.build_context"), ("a.generate", "a.format_prompt")])
    results = [{"fqn": "a.generate", "final_score": 0.9, "depth": 0}]

    completed = complete_callees(results, runtime)

    added = {item["fqn"] for item in completed[1:]}
    assert added == {"a.build_context", "a.format_prompt"}
    assert all(item["completion"] for item in completed[1:])
    assert all(item["final_score"] < 0.9 for item in completed[1:])


def test_complete_callees_skips_present_and_unindexed_targets():
    runtime = _runtime([("a.x", "a.y"), ("a.x", "ext.unknown")])
    runtime.chunk_lookup.pop("ext.unknown")
    results = [{"fqn": "a.x", "final_score": 1.0}, {"fqn": "a.y", "final_score": 0.5}]

    assert complete_callees(results, runtime) == results


# ---------------------------------------------------------------------------
# Evidence gaps
# ---------------------------------------------------------------------------


def test_fill_evidence_gaps_adds_only_offered_candidates():
    runtime = _runtime([("api.route", "svc.retrieve"), ("svc.retrieve", "core.pipeline")])
    results = [{"fqn": "core.pipeline", "final_score": 0.8}]
    prompts = []

    def llm(prompt):
        prompts.append(prompt)
        return '{"needed": ["svc.retrieve", "made.up.symbol"]}' if len(prompts) == 1 else (
            'Sure: {"needed": ["api.route"]}'
        )

    filled = fill_evidence_gaps("trace from the api", results, runtime, llm, mode=QueryMode.WORKFLOW)

    assert [item["fqn"] for item in filled] == ["core.pipeline", "svc.retrieve", "api.route"]
    assert all(item["requested"] for item in filled[1:])
    assert "made.up.symbol" not in {item["fqn"] for item in filled}
    assert "svc.retrieve" in prompts[0]


def test_fill_evidence_gaps_is_noop_for_symbol_lookup_and_on_errors():
    runtime = _runtime([("a.x", "a.y")])
    results = [{"fqn": "a.x", "final_score": 1.0}]

    def boom(prompt):
        raise RuntimeError("provider down")

    assert fill_evidence_gaps("q", results, runtime, boom, mode=QueryMode.SYMBOL_LOOKUP) == results
    assert fill_evidence_gaps("q", results, runtime, boom, mode=QueryMode.WORKFLOW) == results
    assert fill_evidence_gaps("q", results, runtime, lambda p: "no json", mode=None) == results


def test_requested_symbols_claim_context_budget_first():
    runtime = _runtime([], extra=["a.big", "a.needed"])
    runtime.chunk_lookup["a.big"].code = "x" * 900
    runtime.chunk_lookup["a.needed"].code = "y" * 900
    results = [
        {"fqn": "a.big", "final_score": 0.9},
        {"fqn": "a.needed", "final_score": 0.1, "requested": True},
    ]

    context = build_context(results, runtime, max_chars=1400)

    assert "a.needed" in context
    assert "a.big" not in context


# ---------------------------------------------------------------------------
# Call resolution across source roots, and expansion de-duplication
# ---------------------------------------------------------------------------


def test_import_targets_resolve_through_src_layout_prefix():
    from kernel_mind.graph.resolve_calls import resolve_all_calls

    callee = _chunk("src.pkg.expand.expand_context")
    callee.name = "expand_context"
    caller = _chunk("src.pkg.pipeline.retrieve")
    caller.name = "retrieve"
    caller.module = "src.pkg.pipeline"
    caller.calls = ["expand_context"]
    caller.imports = {"expand_context": "pkg.expand.expand_context"}

    resolve_all_calls([callee, caller])

    assert caller.calls == ["src.pkg.expand.expand_context"]


def test_expansion_does_not_duplicate_nodes_or_visit_placeholders():
    from kernel_mind.retrieval.expand import expand_context

    class Graph(_Graph):
        def get_node_type(self, fqn):
            return self.nodes[fqn].get("node_type") if fqn in self.nodes else None

        def compute_weighted_connectivity(self, fqn):
            return float(self.degree(fqn))

        def get_degree(self, fqn):
            return self.degree(fqn)

    graph = Graph()
    for name in ("a", "b", "c"):
        graph.add_node(name, node_type="function")
    graph.add_edges_from([("a", "c"), ("b", "c"), ("c", "external.builtin")])

    seeds = [
        {"chunk": SimpleNamespace(fqn="a"), "score": 0.2},
        {"chunk": SimpleNamespace(fqn="b"), "score": 1.0},
    ]
    expanded = expand_context(seeds, graph, "query", max_depth=2, max_nodes=10)

    fqns = [node["fqn"] for node in expanded]
    assert len(fqns) == len(set(fqns))
    assert "external.builtin" not in fqns
