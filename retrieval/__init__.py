"""
Retrieval module for kernel-mind.

Provides hybrid retrieval, ranking, reranking, and graph expansion.
"""

# Core modules (lightweight)
from retrieval.bm25 import BM25Retriever
from retrieval.expand import expand_context
from retrieval.hybrid import HybridRetriever
from retrieval.rank import compute_query_overlap, rank_expansion_results, score_node
from retrieval.tokenizer import (
    LexicalTokenizer,
    TokenizerConfig,
    TokenizerMode,
    TreeSitterTokenizer,
    bm25_tokenize,
    create_tokenizer,
    tokenize,
)

# Heavy modules (lazy-loaded)
_heavy_modules = {
    "EmbeddingRetriever": "retrieval.embeddings",
    "CrossEncoderReranker": "retrieval.rerank",
    "retrieve_context": "retrieval.pipeline",
}

def __getattr__(name):
    """Lazy-load heavy modules."""
    if name in _heavy_modules:
        module = __import__(_heavy_modules[name], fromlist=[name])
        return getattr(module, name)
    raise AttributeError(f"module 'retrieval' has no attribute '{name}'")

__all__ = [
    "BM25Retriever",
    "EmbeddingRetriever",
    "HybridRetriever",
    "CrossEncoderReranker",
    "expand_context",
    "rank_expansion_results",
    "score_node",
    "compute_query_overlap",
    "retrieve_context",
    "tokenize",
    "bm25_tokenize",
    "LexicalTokenizer",
    "TreeSitterTokenizer",
    "TokenizerConfig",
    "TokenizerMode",
    "create_tokenizer",
]

