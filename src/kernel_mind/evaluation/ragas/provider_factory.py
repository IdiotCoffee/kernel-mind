"""Build RAGAS-compatible judge LLMs."""

import os

from langchain_core.embeddings import Embeddings
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper

from kernel_mind.evaluation.ragas.config import EVAL_CONFIGS, JUDGE_EMBEDDING_MODEL


class _SentenceTransformerEmbeddings(Embeddings):
    """Minimal LangChain embeddings over sentence-transformers.

    ragas 0.4.3's own HuggingfaceEmbeddings is abstract and cannot be built.
    """

    def __init__(self, model_name: str, device: str = "cpu"):
        from sentence_transformers import SentenceTransformer

        # ragas logs ``model`` as a string, so the encoder lives elsewhere.
        self.model = model_name
        self._encoder = SentenceTransformer(model_name, device=device)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encoder.encode(texts, normalize_embeddings=True).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def build_judge_embeddings():
    """Embeddings for answer relevancy (local, CPU)."""
    return LangchainEmbeddingsWrapper(_SentenceTransformerEmbeddings(JUDGE_EMBEDDING_MODEL))


def build_evaluator(config_name: str):
    """Return a LangchainLLMWrapper suitable for ragas.evaluate()."""
    if config_name not in EVAL_CONFIGS:
        raise ValueError(
            f"Unknown evaluator '{config_name}'. Choose from: {list(EVAL_CONFIGS)}"
        )

    config = EVAL_CONFIGS[config_name]
    provider = config["provider"]

    if provider == "ollama":
        llm = ChatOllama(
            model=config["model"],
            temperature=config["temperature"],
            num_ctx=config["num_ctx"],
            num_predict=config["num_predict"],
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        )
    elif provider == "openai":
        llm = ChatOpenAI(
            model=config["model"],
            temperature=config["temperature"],
            max_completion_tokens=config["max_tokens"],
            api_key=os.getenv("OPENAI_API_KEY"),
        )
    elif provider == "sarvam":
        raise NotImplementedError(
            "Sarvam as a RAGAS judge needs a LangChain chat wrapper; use qwen_local or gpt4o_mini."
        )
    else:
        raise ValueError(f"Unknown provider: {provider}")

    return LangchainLLMWrapper(llm)
