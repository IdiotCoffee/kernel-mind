import json

from kernel_mind.retrieval.bm25 import BM25Retriever
from kernel_mind.retrieval.embeddings import DEFAULT_EMBEDDING_MODEL, EmbeddingRetriever
from kernel_mind.retrieval.hybrid import HybridRetriever
from kernel_mind.retrieval.rerank import CrossEncoderReranker
from kernel_mind.storage.manifest import build_manifest
from kernel_mind.storage.paths import ensure_repo_dirs
from kernel_mind.storage.persistence import (
    load_bm25,
    load_chunks,
    load_faiss_index,
    load_graph,
    save_bm25,
    save_chunks,
    save_faiss_index,
    save_graph,
)


class RepositoryRuntime:
    """
    Persistent repository retrieval runtime.

    Holds:
    - chunks
    - graph
    - FAISS
    - BM25
    - retrievers
    """

    def __init__(
        self,
        repo_id,
        chunks,
        graph,
        embedding_model=DEFAULT_EMBEDDING_MODEL,
        device=None,
        *,
        skip_encode: bool = False,
    ):
        from kernel_mind.utils.device import get_device

        self.repo_id = repo_id

        self.chunks = chunks
        self.chunk_lookup = {chunk.fqn: chunk for chunk in chunks}

        self.graph = graph

        self.embedding_model = embedding_model
        # ``device`` is where the embedding model runs. The reranker has
        # its own setting (RERANKER_DEVICE) and stays on the CPU by default.
        device = device or get_device("embedding")

        self.device = device

        # -----------------------------------
        # Build retrievers
        # -----------------------------------

        self.embedding_retriever = EmbeddingRetriever(
            chunks=chunks,
            model_name=embedding_model,
            device=device,
            skip_encode=skip_encode,
        )

        self.bm25_retriever = BM25Retriever(
            chunks=chunks,
        )

        # self.hybrid_retriever = HybridRetriever(
        #     chunks=chunks,
        #     device=device,
        # )
        self.hybrid_retriever = HybridRetriever(
            embedding_retriever=self.embedding_retriever,
            bm25_retriever=self.bm25_retriever,
        )
        self.reranker = CrossEncoderReranker(
            device=get_device("reranker"),
        )

    # =====================================================
    # Persistence
    # =====================================================

    def save(self):

        # -----------------------------------
        # Save chunks
        # -----------------------------------

        save_chunks(
            self.repo_id,
            self.chunks,
        )

        # -----------------------------------
        # Save graph
        # -----------------------------------

        save_graph(
            self.repo_id,
            self.graph,
        )

        # -----------------------------------
        # Save FAISS
        # -----------------------------------

        save_faiss_index(
            self.repo_id,
            self.embedding_retriever.index,
            self.embedding_retriever.chunk_id_map,
        )

        # -----------------------------------
        # Save BM25
        # -----------------------------------

        save_bm25(
            self.repo_id,
            self.bm25_retriever.bm25,
        )

        # -----------------------------------
        # Save manifest
        # -----------------------------------

        manifest = build_manifest(
            repo_id=self.repo_id,
            chunks=self.chunks,
            graph=self.graph,
            embedding_model=self.embedding_model,
        )

        repo_path = ensure_repo_dirs(self.repo_id)

        with (repo_path / "manifest.json").open("w") as f:
            json.dump(
                manifest,
                f,
                indent=2,
            )

    # =====================================================
    # Load
    # =====================================================

    @classmethod
    def load(
        cls,
        repo_id,
        device=None,
    ):

        chunks = load_chunks(repo_id)

        graph = load_graph(repo_id)

        # Queries must be encoded with the model that built the index.
        manifest_path = ensure_repo_dirs(repo_id) / "manifest.json"
        embedding_model = DEFAULT_EMBEDDING_MODEL
        if manifest_path.exists():
            with manifest_path.open() as f:
                embedding_model = json.load(f).get("embedding_model", embedding_model)

        instance = cls(
            repo_id=repo_id,
            chunks=chunks,
            graph=graph,
            embedding_model=embedding_model,
            device=device,
            skip_encode=True,
        )

        # -----------------------------------
        # Restore FAISS
        # -----------------------------------

        (
            faiss_index,
            chunk_id_map,
        ) = load_faiss_index(repo_id)

        instance.embedding_retriever.index = faiss_index

        instance.embedding_retriever.chunk_id_map = chunk_id_map

        # -----------------------------------
        # Restore BM25
        # -----------------------------------

        instance.bm25_retriever.bm25 = load_bm25(repo_id)

        return instance
