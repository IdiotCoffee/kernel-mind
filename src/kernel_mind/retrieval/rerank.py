import os

from sentence_transformers import CrossEncoder

from kernel_mind.retrieval.tokenizer import match_tokenize

DEBUG = False

# Code-aware multilingual reranker (Apache-2.0). The previous default,
# ms-marco-MiniLM-L-6-v2, was trained on web passages and rarely
# distinguished between code chunks. Override with RERANKER_MODEL; for a
# lighter CPU footprint use "BAAI/bge-reranker-base".
DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
RERANKER_MAX_LENGTH = 512

# Weight of the cross-encoder in the final blend (rest: graph ranking).
CROSS_ENCODER_WEIGHT = 0.5

RERANKER_DOCSTRING_CHARS = 350
RERANKER_CODE_CHARS = 1500
RERANKER_HEAD_CHARS = 600
RERANKER_TAIL_CHARS = 250


def _best_window(body: str, query: str | None, width: int) -> str:
    """Return the line-aligned window of ``body`` that best matches the query."""
    if len(body) <= width:
        return body
    if not query:
        return body[:width]

    query_tokens = set(match_tokenize(query))
    lines = body.splitlines(keepends=True)

    best_text = body[:width]
    best_hits = -1
    for start in range(len(lines)):
        window = []
        size = 0
        for line in lines[start:]:
            if size + len(line) > width and window:
                break
            window.append(line)
            size += len(line)
        text = "".join(window)
        hits = len(query_tokens.intersection(match_tokenize(text)))
        if hits > best_hits:
            best_hits = hits
            best_text = text
    return best_text


def _code_excerpt(code: str, query: str | None = None) -> str:
    """
    Compact code sample for the cross-encoder.

    Keeps the head (signature + setup), the tail (what is returned), and
    the middle window that best matches the query, so the reranker sees the
    relevant logic of a long function instead of only its two ends.
    """
    if len(code) <= RERANKER_CODE_CHARS:
        return code

    head = code[:RERANKER_HEAD_CHARS]
    tail = code[-RERANKER_TAIL_CHARS:]
    middle_width = RERANKER_CODE_CHARS - RERANKER_HEAD_CHARS - RERANKER_TAIL_CHARS
    middle = _best_window(
        code[RERANKER_HEAD_CHARS:-RERANKER_TAIL_CHARS], query, middle_width
    )
    return f"{head}\n... [omitted] ...\n{middle}\n... [omitted] ...\n{tail}"


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str | None = None,
        device: str = "cpu",
    ):
        model_name = model_name or os.getenv("RERANKER_MODEL", DEFAULT_RERANKER_MODEL)
        self.model_name = model_name
        self.model = CrossEncoder(
            model_name,
            device=device,
            max_length=RERANKER_MAX_LENGTH,
        )

    def build_pair(
        self,
        query: str,
        chunk,
    ) -> list[str]:

        parts = [
            f"FQN: {chunk.fqn}",
            f"TYPE: {chunk.type}",
        ]

        if chunk.docstring:
            docstring = chunk.docstring.strip()
            if len(docstring) > RERANKER_DOCSTRING_CHARS:
                docstring = docstring[:RERANKER_DOCSTRING_CHARS] + " ... [truncated]"
            parts.append(f"DOCSTRING: {docstring}")

        if chunk.code:
            parts.append(f"CODE EXCERPT:\n{_code_excerpt(chunk.code, query)}")

        text = "\n".join(parts)

        return [query, text]

    def rerank(
        self,
        query: str,
        candidates: list[dict],
        chunk_lookup: dict,
        top_k: int = 10,
    ) -> list[dict]:
        pairs = []

        valid_candidates = []

        # -----------------------------------
        # Build query/chunk pairs
        # -----------------------------------

        for item in candidates:
            chunk = chunk_lookup.get(item["fqn"])

            if not chunk:
                continue

            pair = self.build_pair(
                query=query,
                chunk=chunk,
            )

            pairs.append(pair)

            valid_candidates.append((item, chunk))

        if not valid_candidates:
            return []

        # -----------------------------------
        # Cross-encoder scoring
        # -----------------------------------

        scores = self.model.predict(
            pairs,
            batch_size=8,
            show_progress_bar=False,
        )

        reranked = []

        # -----------------------------------
        # Normalize cross-encoder scores
        # -----------------------------------

        min_score = float(min(scores))
        max_score = float(max(scores))
        score_range = max_score - min_score

        candidate_scores = [float(item.get("score", 0)) for item, _ in valid_candidates]
        min_candidate_score = min(candidate_scores)
        max_candidate_score = max(candidate_scores)
        candidate_score_range = max_candidate_score - min_candidate_score

        reranked = []

        for (item, _chunk), score in zip(valid_candidates, scores, strict=False):
            # -----------------------------------
            # Min-max normalization
            # -----------------------------------

            if score_range == 0:
                normalized_cross_score = 0.5
            else:
                normalized_cross_score = (float(score) - min_score) / score_range

            base_score = float(item.get("score", 0))
            if candidate_score_range == 0:
                normalized_candidate_score = 0.5
            else:
                normalized_candidate_score = (
                    base_score - min_candidate_score
                ) / candidate_score_range

            # Both scores are now in [0, 1], so the blend weights have a
            # predictable influence on the final order.
            final_score = (
                normalized_candidate_score * (1 - CROSS_ENCODER_WEIGHT)
                + normalized_cross_score * CROSS_ENCODER_WEIGHT
            )
            reranked.append(
                {
                    **item,
                    "cross_score": float(score),
                    "normalized_candidate_score": round(normalized_candidate_score, 4),
                    "normalized_cross_score": round(
                        normalized_cross_score,
                        4,
                    ),
                    "final_score": round(
                        final_score,
                        4,
                    ),
                }
            )

        # -----------------------------------
        # Final sort
        # -----------------------------------

        reranked.sort(
            key=lambda x: x["final_score"],
            reverse=True,
        )
        if DEBUG:
            print("\nRERANK DEBUG:\n")

            for item in reranked[:10]:
                print(
                    item["fqn"],
                    "| graph =",
                    round(item["score"], 4),
                    "| cross =",
                    round(item["cross_score"], 4),
                    "| norm =",
                    round(item["normalized_cross_score"], 4),
                    "| final =",
                    round(item["final_score"], 4),
                )
        return reranked[:top_k]
