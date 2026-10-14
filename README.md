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

- Python 3.11+
- Node.js 20+
- uv (recommended) or pip
- Ollama (for local models) or API keys for OpenAI/Sarvam

### Installation

```bash
# Clone
git clone <repo>
cd kernel-mind

# Backend
uv sync --dev

# Frontend
cd ui && npm install && cd ..

# Environment
cp .env.example .env
# Edit .env with your API keys
```

### Run with Docker (Recommended)

```bash
# Optional once (only needed for OpenAI/Sarvam API keys)
cp .env.example .env

docker compose up --build
```

Starts API + UI + Ollama and pulls `llama3.1`.

- UI: http://localhost:5173  
- API: http://localhost:8000  

First build is slow (embeddings stack). Re-runs are much faster.

### Run Locally

```bash
# Terminal 1: API
uv run uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

# Terminal 2: UI
cd ui && npm run dev

# Terminal 3: Ollama (optional)
ollama serve
```

## Configuration

Copy `.env.example` to `.env` and configure:

```bash
# LLM Provider: ollama, openai, sarvam
LLM_PROVIDER=ollama
LLM_MODEL=llama3.1

# API Keys (for cloud providers)
OPENAI_API_KEY=your_key
SARVAM_API_KEY=your_key

# Ollama (local)
OLLAMA_BASE_URL=http://localhost:11434

# Embedding model
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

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
uv run python chat_cli.py full-stack-fastapi-template
```

## Project Structure

```
kernel-mind/
├── api/                    # FastAPI backend
│   ├── main.py            # REST + WebSocket endpoints
│   └── services/          # Indexer, Retriever, Generator
├── ui/                     # Svelte 5 frontend
│   ├── src/
│   │   ├── App.svelte     # Main layout
│   │   ├── lib/
│   │   │   ├── components/  # SetupPanel, FileTree, CodeViewer, TraceGraph, ChatSidebar
│   │   │   ├── stores/      # Svelte stores (repo, progress, chat, trace)
│   │   │   └── api.js       # API client + WebSocket
│   │   └── main.js
│   └── package.json
├── chat_cli.py             # Simple CLI for testing
├── docker-compose.yml      # Full stack deployment
├── Dockerfile.api          # API container
├── ui/Dockerfile           # UI container
└── pyproject.toml          # Python deps + tooling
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

YAML-based templates in `generation/prompts/` with LangChain's ChatPromptTemplate.

## License

MIT