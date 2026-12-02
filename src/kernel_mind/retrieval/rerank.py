
from sentence_transformers import CrossEncoder

DEBUG = False
RERANKER_DOCSTRING_CHARS = 350
RERANKER_CODE_CHARS = 900
RERANKER_CODE_EDGE_CHARS = RERANKER_CODE_CHARS // 2


def _code_excerpt(code: str) -> str:
    """Keep a compact code sample from both ends of a potentially long symbol."""
    if len(code) <= RERANKER_CODE_CHARS:
        return code

    edge = RERANKER_CODE_EDGE_CHARS
    return f"{code[:edge]}\n... [middle omitted for reranking] ...\n{code[-edge:]}"


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str = "cpu",
    ):
        self.model = CrossEncoder(
            model_name,
            device=device,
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
            parts.append(f"CODE EXCERPT:\n{_code_excerpt(chunk.code)}")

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
            final_score = normalized_candidate_score * 0.7 + normalized_cross_score * 0.3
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
