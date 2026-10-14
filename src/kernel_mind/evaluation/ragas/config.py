"""Evaluator LLM configs for RAGAS judging."""

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BENCHMARK = PACKAGE_ROOT / "datasets" / "auth_workflows.json"

EVAL_CONFIGS = {
    # Local judge — keep context window modest for 6–8GB GPUs
    "qwen_local": {
        "provider": "ollama",
        "model": "qwen2.5:7b",
        "temperature": 0,
        "num_ctx": 8192,
        "num_predict": 512,
    },
    "llama_local": {
        "provider": "ollama",
        "model": "llama3.1:8b",
        "temperature": 0,
        "num_ctx": 8192,
        "num_predict": 512,
    },
    "gpt4o_mini": {
        "provider": "openai",
        "model": "gpt-4o-mini",
        "temperature": 0,
        # Faithfulness NLI over code contexts needs headroom
        "max_tokens": 4096,
    },
    "sarvam": {
        "provider": "sarvam",
        "model": "sarvam-105b",
        "temperature": 0,
        "max_tokens": 2048,
    },
}

# Max chars per retrieved chunk sent to the judge (speeds NLI / precision)
CONTEXT_CHAR_LIMIT = 1800
