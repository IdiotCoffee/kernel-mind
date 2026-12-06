from collections import defaultdict

from kernel_mind.retrieval.rank import compute_query_overlap

DEBUG = False


class HybridRetriever:
    def __init__(
        self,
        embedding_retriever,
        bm25_retriever,
    ):

        self.embedding_retriever = embedding_retriever
        self.bm25_retriever = bm25_retriever

    # =====================================================
    # Reciprocal Rank Fusion
    # =====================================================

    def reciprocal_rank_fusion(
        self,
        bm25_results: list[dict],
        embedding_results: list[dict],
        k: int = 60,
    ) -> list[dict]:
        """
        Reciprocal Rank Fusion (RRF)

        Combines rankings from:
        - BM25
        - embeddings
        """

        scores = defaultdict(float)

        chunk_lookup = {}

        # -----------------------------------
        # BM25 contribution
        # -----------------------------------

        for rank, item in enumerate(bm25_results):
            chunk = item["chunk"]

            chunk_lookup[chunk.fqn] = chunk

            scores[chunk.fqn] += 1 / (k + rank + 1)

        # -----------------------------------
        # Embedding contribution
        # -----------------------------------

        for rank, item in enumerate(embedding_results):
            chunk = item["chunk"]

            chunk_lookup[chunk.fqn] = chunk

            scores[chunk.fqn] += 1 / (k + rank + 1)

        fused = []

        for fqn, score in scores.items():
            fused.append(
                {
                    "fqn": fqn,
                    "score": score,
                    "chunk": chunk_lookup[fqn],
                }
            )

        fused.sort(
            key=lambda x: x["score"],
            reverse=True,
        )

        return fused

    # =====================================================
    # Query-Aware Seed Reranking
    # =====================================================

    def rerank_by_query_alignment(
        self,
        query: str,
        candidates: list[dict],
    ) -> list[dict]:
        """
        Re-anchor hybrid retrieval results
        to query intent BEFORE graph expansion.

        This improves:
        - workflow locality
        - semantic precision
        - seed quality
        """

        reranked = []

        # RRF scores are tiny (at most 2 / (k + 1) ~= 0.033) while the
        # overlap score is in [0, 1]. Normalize RRF to [0, 1] first so the
        # 0.7 / 0.3 weights mean what they say; otherwise a single matching
        # name token outweighs the whole BM25 + embedding signal.
        max_base = max((item["score"] for item in candidates), default=0.0)

        for item in candidates:
            chunk = item["chunk"]

            base_score = item["score"] / max_base if max_base > 0 else 0.0

            # -----------------------------------
            # Query-symbol overlap
            # -----------------------------------

            overlap_score = compute_query_overlap(
                query=query,
                fqn=chunk.fqn,
            )

            # -----------------------------------
            # Query-aware blended score
            # -----------------------------------

            final_score = base_score * 0.7 + overlap_score * 0.3

            reranked.append(
                {
                    **item,
                    "score": round(final_score, 4),
                    "overlap_score": round(overlap_score, 4),
                }
            )

        reranked.sort(
            key=lambda x: x["score"],
            reverse=True,
        )

        # -----------------------------------
        # Debug
        # -----------------------------------
        if DEBUG:
            print("\nHYBRID QUERY RERANK:\n")

            for item in reranked[:10]:
                print(
                    item["fqn"],
                    "| base =",
                    round(item["score"], 4),
                    "| overlap =",
                    item["overlap_score"],
                )

        return reranked

    # =====================================================
    # Factory
    # =====================================================

    @classmethod
    def from_chunks(cls, chunks, embedding_model=None, device="cpu"):
        """Create HybridRetriever from chunks directly."""
        from kernel_mind.retrieval.bm25 import BM25Retriever
        from kernel_mind.retrieval.embeddings import DEFAULT_EMBEDDING_MODEL, EmbeddingRetriever

        embedding_retriever = EmbeddingRetriever(
            chunks=chunks,
            model_name=embedding_model or DEFAULT_EMBEDDING_MODEL,
            device=device,
        )

        bm25_retriever = BM25Retriever(chunks=chunks)

        return cls(
            embedding_retriever=embedding_retriever,
            bm25_retriever=bm25_retriever,
        )

    # =====================================================
    # Search
    # =====================================================

    def search(
        self,
        query: str,
        top_k: int = 10,
        use_bm25: bool = True,
    ) -> list[dict]:

        # -----------------------------------
        # BM25 retrieval
        # -----------------------------------

        bm25_results = (
            self.bm25_retriever.search(query=query, top_k=top_k)
            if use_bm25 else []
        )

        # -----------------------------------
        # Embedding retrieval
        # -----------------------------------

        embedding_results = self.embedding_retriever.search(
            query=query,
            top_k=top_k,
        )

        # -----------------------------------
        # Hybrid fusion
        # -----------------------------------

        fused = self.reciprocal_rank_fusion(
            bm25_results=bm25_results,
            embedding_results=embedding_results,
        )

        # -----------------------------------
        # Query-aware reranking
        # -----------------------------------

        reranked = self.rerank_by_query_alignment(
            query=query,
            candidates=fused,
        )

        return reranked[:top_k]
