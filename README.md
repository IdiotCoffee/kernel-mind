# Kernel Mind

Repository reasoning assistant with graph-aware retrieval.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Frontend (Svelte 5)                     │
│  ┌─────────────────┐  ┌─────────────────┐                   │
│  │  Repo Input     │  │  Progress Log   │                   │
│  │  LLM Selector   │  │  Terminal Style │                   │
│  └────────┬────────┘  └────────┬────────┘                   │
│           │                    │                             │
│           ▼                    ▼                             │
│  ┌─────────────────────────────────────────────┐            │
│  │           Chat Sidebar (Right)              │            │
│  │  ┌───────────────────────────────────────┐  │            │
│  │  │         Trace Graph (Top-Left)        │  │            │
│  │  │    Cytoscape.js DAG Visualization     │  │            │
│  │  └───────────────────────────────────────┘  │            │
│  └─────────────────────────────────────────────┘            │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                     Backend (FastAPI)                       │
│  WebSocket for progress streaming + REST for queries        │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                     Python Core                             │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────────┐   │
│  │ Parser   │ │  Graph   │ │ Retrieval│ │  Generation  │   │
│  │ (AST)    │ │ (NetworkX)│ │ (Hybrid) │ │ (LLM)        │   │
│  └──────────┘ └──────────┘ └──────────┘ └──────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

## Quick Start

### Prerequisites

- Docker (for the recommended path), or Python 3.11+ / Node.js 20+ / uv for local dev
- [Ollama](https://ollama.com) on your machine with at least one model (`ollama pull llama3.1`), **or** an OpenAI/Sarvam API key entered in the UI

### Run with Docker (Recommended)

No `.env` required for Ollama.

```bash
# On the host (once)
ollama serve          # if not already running
ollama pull llama3.1  # or any model you prefer

# Linux: allow Docker to reach Ollama on the host
# OLLAMA_HOST=0.0.0.0 ollama serve

docker compose up --build
```

Starts API + UI only. LLM calls go to **your host Ollama** (models you already installed).

- UI: http://localhost:5173  
- API: http://localhost:8000  

First build is slow (embeddings stack). Re-runs are much faster.

Cloud keys (OpenAI/Sarvam): enter them in the UI — they stay in the browser session and are not written to disk.

### Run Locally

```bash
# Terminal 1: API
uv run uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

# Terminal 2: UI
cd apps/ui && npm run dev

# Terminal 3: Ollama
ollama serve
```

## Configuration

`.env` is optional. See `.env.example` for overrides (`OLLAMA_BASE_URL`, embedding models, etc.). API keys are meant to be entered in the UI, not stored in `.env`.

## Usage

### Web UI

1. Open http://localhost:5173
2. Enter repository URL (or leave empty for default)
3. Select LLM provider
4. Enter API key if using cloud provider
5. Click "Start Indexing"
6. Watch progress log
7. Chat with the repository

### CLI Chat (Testing)

```bash
uv run python scripts/chat_cli.py full-stack-fastapi-template
```

## Project Structure

```
kernel-mind/
├── apps/
│   ├── api/                # FastAPI backend
│   │   ├── main.py         # REST + WebSocket endpoints
│   │   └── services/       # Indexer, Retriever, Generator
│   └── ui/                 # Svelte 5 frontend
│       ├── src/
│       │   ├── App.svelte
│       │   ├── lib/
│       │   │   ├── components/
│       │   │   ├── stores/
│       │   │   └── api.js
│       │   └── main.js
│       ├── Dockerfile
│       └── package.json
├── src/kernel_mind/        # Core library (parser, graph, retrieval, generation, …)
├── scripts/                # Dev CLIs (chat_cli, main)
├── docker-compose.yml
├── Dockerfile.api
└── pyproject.toml
```

## Development

### Linting & Formatting

```bash
uv run ruff check .
uv run ruff format .
```

### Tests

```bash
uv run pytest tests/ -v
```

### Type Checking

```bash
uv run mypy .
```

## Architecture Details

### Retrieval Pipeline

1. **Hybrid Retrieval**: BM25 + Embeddings (Sentence Transformers) with RRF
2. **Graph Expansion**: Query-aware propagation with depth decay
3. **Graph Ranking**: Propagation score + proximity + connectivity + query overlap + operation match
4. **Cross-Encoder Reranking**: ms-marco-MiniLM-L-6-v2

### Graph

- NetworkX DiGraph with weighted edges
- Edge types: call, framework, semantic
- Serialization for persistence

### LLM Providers

- **Ollama**: Local models (llama3.1, codellama, mistral)
- **OpenAI**: gpt-4o, gpt-4o-mini, gpt-3.5-turbo
- **Sarvam**: sarvam-105b

### Prompt Templates

YAML-based templates in `src/kernel_mind/generation/prompts/` with LangChain's ChatPromptTemplate.

## License

MIT