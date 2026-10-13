from typing import List

from rank_bm25 import BM25Okapi

from db.models import CodeChunk
from retrieval.tokenizer import bm25_tokenize


class BM25Retriever:
    def __init__(
        self,
        chunks: List[CodeChunk],
    ):
        self.chunks = chunks

        self.documents = []

        # -----------------------------------
        # Build tokenized corpus
        # -----------------------------------

        for chunk in chunks:
            doc = self.build_document(chunk)

            self.documents.append(bm25_tokenize(doc))

        # -----------------------------------
        # Initialize BM25
        # -----------------------------------

        self.bm25 = BM25Okapi(self.documents)

    def build_document(
        self,
        chunk: CodeChunk,
    ) -> str:
        """
        Build searchable lexical document.
        """

        parts = [
            chunk.fqn,
            chunk.type,
            chunk.module,
        ]

        # -----------------------------------
        # Add docstring
        # -----------------------------------

        if chunk.docstring:
            parts.append(chunk.docstring)

        # -----------------------------------
        # Add raw code
        # -----------------------------------

        if chunk.code:
            parts.append(chunk.code)

        # -----------------------------------
        # Add calls
        # -----------------------------------

        if chunk.calls:
            parts.extend(chunk.calls)

        # -----------------------------------
        # Add imports
        # -----------------------------------

        if chunk.imports:
            parts.extend(chunk.imports.keys())

            parts.extend(chunk.imports.values())

        return "\n".join(parts)

    def search(
        self,
        query: str,
        top_k: int = 10,
    ) -> List[dict]:

        tokenized_query = bm25_tokenize(query)

        scores = self.bm25.get_scores(tokenized_query)

        results = []

        for idx, score in enumerate(scores):
            results.append(
                {
                    "score": float(score),
                    "chunk": self.chunks[idx],
                }
            )

        results.sort(
            key=lambda x: x["score"],
            reverse=True,
        )

        return results[:top_k]
