# Kernel Mind

*Graph-aware repository intelligence engine for grounded code retrieval, workflow reconstruction, and repository reasoning.*

I built Kernel Mind to answer questions about a codebase, not by dumping the whole repo into a prompt, but by retrieving the right symbols, walking the call graph, and generating an answer you can actually trust.

```mermaid
flowchart LR
  A[Clone / paste repo URL] --> B[Parse Python AST]
  B --> C[Build call graph]
  C --> D[Index: BM25 + embeddings]
  D --> E[Ask a question]
  E --> F[Hybrid retrieve]
  F --> G[Graph expand + rank]
  G --> H[Rerank]
  H --> I[Generate answer]
  I --> J[Trace + sources in the UI]
```

## Inspiration

I wanted to learn how coding IDEs like VSCode, Cursor, etc integrate AI to answer questions, make changes in the code and navigate a large code-base. I knew that giving an entire code-base to the LLM would likely break it's context window. I also wanted to gain a deeper understanding of the semantic search, the retrieval pipelines and cross-encoding which went into making agentic coding IDEs.

I had also learnt the importance of traceability after spending time at my profession. I wanted the end result to tell the user exactly how it got to the answer that it did.
## How it works

1. **Index** — I clone the repo, parse Python files, build a NetworkX call graph, and store BM25 + FAISS indexes under `.kernelmind/`.
2. **Retrieve** — hybrid search finds seed chunks; graph expansion pulls in callers/callees; a cross-encoder reranks.
3. **Answer** — the LLM only sees the structured context I built; the UI shows the answer, sources, and a trace graph.

## Screenshots

![welome page](docs/images/welcome-page.png)
![working](docs/images/working.png)

## How to get it working:

The most reliable way to show this is:

```bash
git clone https://github.com/IdiotCoffee/kernel-mind
cd kernel-mind
OLLAMA_HOST=0.0.0.0 ollama serve   # separate terminal; pull a model first
docker compose up --build
```

Then open http://localhost:5173.

*To check out how it works, please navigate to the video demo I have attached.*

## Run it

### Docker (recommended)

You need Docker and [Ollama](https://ollama.com) on the host (or an OpenAI / Sarvam key entered in the UI).

```bash
# Terminal 1 — Linux: bind so containers can reach Ollama
OLLAMA_HOST=0.0.0.0 ollama serve
ollama pull qwen3:8b   # or any model you like

# Terminal 2
docker compose up --build
```

- UI: http://localhost:5173  
- API: http://localhost:8000  

>No `.env` is required for Ollama. Cloud keys stay in the browser session and are not written to disk. First build is slow because of the embedding stack; later runs are much faster.

On Linux, Compose uses host networking so the API can talk to local Ollama.

### Without Docker

```bash
uv sync
cd apps/ui && npm install && cd ../..

# Terminal 1
uv run uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

# Terminal 2
cd apps/ui && npm run dev

# Terminal 3
ollama serve
```

### Scripts I use for debugging and eval

```bash
# Smoke-test chat against an already-indexed repo
uv run python scripts/chat_cli.py full-stack-fastapi-template

# Full RAGAS run (needs: uv sync --extra eval, and OPENAI_API_KEY for gpt-4o-mini judge)

EXPORT OPENAI_API_KEY = "sk-..."

uv run python scripts/run_ragas_eval.py \
  --repo-id full-stack-fastapi-template \
  --repo-path repos/full-stack-fastapi-template \
  --evaluator gpt4o_mini \
  --answer-provider openai \
  --answer-model gpt-4o-mini
```

## Results

I evaluated on a labelled auth/workflow set for [full-stack-fastapi-template](https://github.com/fastapi/full-stack-fastapi-template) (28 questions).

### Retrieval (my chunk-level labels)

I hand-labelled the expected symbol FQNs for each question, then scored what my pipeline actually returned.

| Metric            | Score |
| ----------------- | ----: |
| Average precision | 0.339 |
| Average recall    | 0.571 |

>*Precision stays lower than recall because top‑3 almost always includes related siblings (e.g. other route handlers in the same file) that aren’t in the label set. That’s expected with a fixed‑k eval; recall is the cleaner number here.*


```bash
uv run python -m kernel_mind.evaluation.benchmarks.retrieval_eval
```

### Answer quality (RAGAS, judge: gpt-4o-mini)

| Metric | Score |
|--------|------:|
| Faithfulness | 0.73 |
| Context precision (no reference) | 0.77 |
| Context recall | 0.50 |

A few judge calls hit token limits and were skipped; the aggregates above are over the completed jobs.

## What precision and recall mean here

When I talk about **retrieval** precision and recall, I mean chunk-level overlap with my labeled set:

- **Precision** — of the documents I retrieved, how many were actually correct?
- **Recall** — of all the correct documents for that question, how many did I retrieve?

High precision with low recall means I returned a tight but incomplete set. High recall with low precision means I found the right pieces but also dragged in noise.

RAGAS **context precision / context recall** are related but judged by an LLM against the answer and reference text, not against my FQN labels — so the numbers are not identical to the table above.

## RAGAS in brief

[RAGAS](https://docs.ragas.io/) is an evaluation toolkit for RAG systems. For each question it looks at the retrieved context and the generated answer, then uses a judge model to score things like:

- **Faithfulness** — do the claims in the answer follow from the retrieved context (hallucination check)?
- **Context precision** — were the retrieved chunks useful for producing that answer?
- **Context recall** — does the retrieved context cover what the reference answer needs?

## Layout

```
kernel-mind/
├── apps/api/           FastAPI
├── apps/ui/            Svelte UI
├── src/kernel_mind/    parsing, graph, retrieval, generation, eval
├── scripts/            chat_cli, RAGAS runner
├── docker-compose.yml
└── docs/images/        screenshots for this README
```
