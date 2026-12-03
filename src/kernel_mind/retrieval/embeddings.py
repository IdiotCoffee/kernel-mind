import os

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from kernel_mind.db.models import CodeChunk

# Override with EMBEDDING_MODEL. Changing the model changes the vector size,
# so existing indexes must be rebuilt (RepositoryRuntime.load reads the
# model an index was built with from its manifest).
DEFAULT_EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-0.6B")

# Tokens per chunk the model reads. Qwen3 accepts far more, but long class
# chunks at full length can exhaust a 6 GB laptop GPU during indexing.
EMBEDDING_MAX_SEQ_LENGTH = 2048
EMBEDDING_BATCH_SIZE = 8

# Instruction prepended to queries (documents are encoded as-is). Models
# not listed use their own "query" prompt, if they define one.
QUERY_INSTRUCTIONS = {
    "Qwen/Qwen3-Embedding-0.6B": (
        "Instruct: Given a question about a code repository, retrieve the "
        "functions, methods and classes that answer it\nQuery:"
    ),
}


def load_embedding_model(model_name: str, device: str) -> SentenceTransformer:
    """Load the embedding model, in half precision on the GPU."""
    model_kwargs = {}
    if device == "cuda":
        import torch

        model_kwargs["dtype"] = torch.float16

    model = SentenceTransformer(
        model_name,
        device=device,
        model_kwargs=model_kwargs,
    )
    if model.max_seq_length is None or model.max_seq_length > EMBEDDING_MAX_SEQ_LENGTH:
        model.max_seq_length = EMBEDDING_MAX_SEQ_LENGTH
    return model


class EmbeddingRetriever:
    def __init__(
        self,
        chunks: list[CodeChunk],
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        device: str = "cpu",
        *,
        skip_encode: bool = False,
    ):
        self.chunks = chunks
        self.chunk_id_map = {idx: chunk.id for idx, chunk in enumerate(chunks)}
        self.model_name = model_name
        # -----------------------------------
        # Load embedding model (query-time encode)
        # -----------------------------------

        self.model = load_embedding_model(model_name, device)

        # -----------------------------------
        # Build semantic documents
        # -----------------------------------

        self.documents = [self.build_document(chunk) for chunk in chunks]
        self.embeddings = None
        self.index: faiss.Index | None = None

        if skip_encode:
            # FAISS index will be restored from disk by the caller
            return

        # -----------------------------------
        # Generate embeddings
        # -----------------------------------

        embeddings = self.model.encode_document(
            self.documents,
            batch_size=EMBEDDING_BATCH_SIZE,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        )

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32,
        )

        self.embeddings = embeddings

        # -----------------------------------
        # Build FAISS index
        # -----------------------------------

        dimension = embeddings.shape[1]

        self.index = faiss.IndexFlatIP(dimension)

        self.index.add(embeddings)  # type: ignore

    def build_document(
        self,
        chunk: CodeChunk,
    ) -> str:
        """
        Build semantic representation
        for embedding generation.
        """

        parts = [
            f"FQN: {chunk.fqn}",
            f"TYPE: {chunk.type}",
        ]

        # -----------------------------------
        # Add code
        # -----------------------------------
        # The docstring is not added separately: it is already part of
        # chunk.code, and repeating it wastes the model's input budget.

        if chunk.code:
            parts.append(chunk.code)

        # -----------------------------------
        # Add call relationships
        # -----------------------------------

        if chunk.calls:
            parts.append("CALLS: " + " ".join(chunk.calls))

        return "\n".join(parts)

    def search(
        self,
        query: str,
        top_k: int = 10,
    ) -> list[dict]:

        # -----------------------------------
        # Encode query
        # -----------------------------------

        query_embedding = self.model.encode_query(
            [query],
            prompt=QUERY_INSTRUCTIONS.get(self.model_name),
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32,
        )

        # -----------------------------------
        # Search FAISS
        # -----------------------------------

        scores, indices = self.index.search(  # type: ignore
            query_embedding,
            top_k,
        )

        results = []

        for score, idx in zip(
            scores[0],
            indices[0], strict=False,
        ):
            chunk = self.chunks[idx]

            results.append(
                {
                    "score": float(score),
                    "chunk": chunk,
                }
            )

        return results
