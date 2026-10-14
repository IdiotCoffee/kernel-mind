"""Convert Kernel Mind eval samples into a RAGAS EvaluationDataset."""

from ragas import EvaluationDataset

from kernel_mind.evaluation.ragas.config import CONTEXT_CHAR_LIMIT


def _truncate(text: str, limit: int = CONTEXT_CHAR_LIMIT) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "\n...[truncated]"


def build_ragas_dataset(samples: list[dict], truncate_contexts: bool = True):
    """
    Build a RAGAS v0.4 EvaluationDataset.

    Expected sample keys from generate_eval_samples:
      question, answer, contexts (list[str]), ground_truth
    """
    rows = []
    for sample in samples:
        contexts = sample.get("contexts") or []
        if truncate_contexts:
            contexts = [_truncate(c) for c in contexts]

        rows.append(
            {
                "user_input": sample["question"],
                "response": sample["answer"],
                "retrieved_contexts": contexts,
                "reference": sample.get("ground_truth") or "",
            }
        )

    return EvaluationDataset.from_list(rows)
