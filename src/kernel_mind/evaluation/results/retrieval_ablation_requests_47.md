# Retrieval ablation — Requests (47 questions)

Run against the Requests slice in `repository_qa_75.json`, using its cached
index in `.kernelmind/repos/requests`.

| Configuration | Precision | Recall |
| --- | ---: | ---: |
| Graph expansion off | 0.390 | 0.598 |
| Graph expansion on | 0.376 | 0.590 |
| K = 10 | 0.164 | 0.814 |
| K = 5 | 0.289 | 0.725 |
| K = 4 | 0.335 | 0.683 |

## Run settings

- 47 Requests questions; one expected-symbol label set per question.
- Hybrid retrieval top K: 5.
- Graph expansion depth: 0 for the off row; 2 for all other rows.
- Graph expansion node budget: 25.
- Cross-encoder reranking: enabled with the configured KernelMind reranker.
- Direct-callee completion: disabled so the K sweep is a strict cutoff.
- Graph off/on comparison uses final K=3. The K sweep uses final K=10, 5,
  and 4, with graph expansion enabled.
- Metrics are macro-averaged per-question symbol-set precision and recall.

These results are for Requests and should not be compared as if they came from
the earlier FastAPI auth benchmark. RAGAS faithfulness/context precision/context
recall are separate answer/context quality measures.
