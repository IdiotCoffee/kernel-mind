"""
Evidence-gap filling: let the LLM ask for graph neighbours it needs.

After retrieval, the generator often knows exactly what is missing
("build_context's implementation is not in context") but cannot fetch it.
This step runs a small selection call before generation:

    question + symbols in context + their uncovered graph neighbours
      → LLM picks the neighbours it needs (JSON)
      → those chunks are appended to the results

The LLM can only choose from candidates the call graph proposes, so it
cannot invent symbols or bypass retrieval: retrieval still decides where
the search starts, and the graph decides what is reachable from there.
Up to ``max_rounds`` rounds let it walk further (e.g. from a pipeline
function to the service that calls it, then to the API route above that).
"""

import json
import re

from kernel_mind.routing.modes import QueryMode

GAP_FILL_MODES = {
    QueryMode.WORKFLOW,
    QueryMode.ARCHITECTURE,
    QueryMode.GENERAL_QA,
}

MAX_CANDIDATES = 40

SELECTION_PROMPT = """You are deciding which extra repository symbols must be read to answer a question.

Question:
{query}

Symbols already in context:
{present}

Candidate symbols NOT yet in context (call-graph neighbours of the symbols above):
{candidates}

Pick the candidates whose code is needed to answer the question completely and
accurately, e.g. a step of a workflow the question asks about, the entry point
that calls into the context, or a function whose behaviour the answer depends on.
Pick at most {limit}. Pick none if the context is already sufficient.

Reply with ONLY a JSON object, no prose:
{{"needed": ["<candidate fqn>", ...]}}"""


def _summary(chunk) -> str:
    doc = (chunk.docstring or "").strip().splitlines()
    first = doc[0][:120] if doc else ""
    location = f"{chunk.file_path}:{chunk.start_line}"
    return f"{location}" + (f" - {first}" if first else "")


def collect_candidates(results, runtime, limit: int = MAX_CANDIDATES) -> dict[str, str]:
    """Uncovered callees/callers of the results, keyed by FQN with a relation label."""
    graph = getattr(runtime, "graph", None)
    if graph is None:
        return {}

    present = {item["fqn"] for item in results}
    candidates: dict[str, str] = {}

    for item in results:
        fqn = item["fqn"]
        neighbours = [(edge["target"], f"called by {fqn}") for edge in graph.get_calls(fqn)]
        neighbours += [(edge["target"], f"calls {fqn}") for edge in graph.get_called_by(fqn)]

        for target, relation in neighbours:
            if len(candidates) >= limit:
                return candidates
            if target in present or target in candidates:
                continue
            if target not in runtime.chunk_lookup:
                continue
            candidates[target] = relation

    return candidates


def _parse_selection(text: str, allowed: set[str]) -> list[str]:
    match = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not match:
        return []
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []

    needed = payload.get("needed", []) if isinstance(payload, dict) else []
    selected = []
    for fqn in needed:
        if isinstance(fqn, str) and fqn in allowed and fqn not in selected:
            selected.append(fqn)
    return selected


def _call_llm(llm_call, prompt: str) -> str:
    response = llm_call(prompt)
    if hasattr(response, "__iter__") and not isinstance(response, str):
        return "".join(response)
    return response or ""


def fill_evidence_gaps(
    query: str,
    results: list[dict],
    runtime,
    llm_call,
    mode=None,
    max_rounds: int = 2,
    max_per_round: int = 4,
) -> list[dict]:
    """
    Return ``results`` plus graph neighbours the LLM says it needs.

    ``llm_call`` takes a prompt string and returns text (or an iterator
    of text). Failures in the selection call never block answering: the
    original results are returned unchanged.
    """

    if mode is not None and mode not in GAP_FILL_MODES:
        return results

    results = list(results)
    lowest = min(
        (float(r.get("final_score", r.get("score", 0))) for r in results),
        default=0.0,
    )

    for round_index in range(max_rounds):
        candidates = collect_candidates(results, runtime)
        if not candidates:
            break

        present_lines = []
        for item in results:
            chunk = runtime.chunk_lookup.get(item["fqn"])
            if chunk is not None:
                present_lines.append(f"- {chunk.fqn} ({_summary(chunk)})")

        candidate_lines = []
        for fqn, relation in candidates.items():
            chunk = runtime.chunk_lookup[fqn]
            candidate_lines.append(f"- {fqn} [{relation}] ({_summary(chunk)})")

        prompt = SELECTION_PROMPT.format(
            query=query,
            present="\n".join(present_lines),
            candidates="\n".join(candidate_lines),
            limit=max_per_round,
        )

        try:
            text = _call_llm(llm_call, prompt)
        except Exception as exc:  # selection is best-effort
            print(f"[EVIDENCE GAPS] selection call failed: {exc}")
            break

        selected = _parse_selection(text, set(candidates))[:max_per_round]
        if not selected:
            break

        for offset, fqn in enumerate(selected):
            chunk = runtime.chunk_lookup[fqn]
            score = round(lowest - 0.001 * (offset + 1) - 0.01 * round_index, 4)
            results.append(
                {
                    "fqn": fqn,
                    "type": chunk.type,
                    "depth": round_index + 1,
                    "score": score,
                    "final_score": score,
                    "requested": True,
                    "requested_reason": candidates[fqn],
                }
            )

        print(f"[EVIDENCE GAPS] round {round_index + 1}: added {selected}")

    return results
