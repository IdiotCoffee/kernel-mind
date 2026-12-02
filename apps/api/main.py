import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .services import GenerationService, RepositoryIndexer, RetrievalService

REPO_ROOT = Path("repos")


class ConnectionManager:
    def __init__(self):
        self.active_connections: dict[str, WebSocket] = {}

    async def connect(self, websocket: WebSocket, client_id: str):
        await websocket.accept()
        self.active_connections[client_id] = websocket

    def disconnect(self, client_id: str):
        self.active_connections.pop(client_id, None)

    async def send_message(self, client_id: str, message: dict):
        if client_id in self.active_connections:
            try:
                await self.active_connections[client_id].send_json(message)
            except Exception:
                self.disconnect(client_id)


manager = ConnectionManager()
indexer = RepositoryIndexer()
retriever = RetrievalService()
generator = GenerationService()


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


app = FastAPI(title="Kernel Mind API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class IndexRequest(BaseModel):
    repo_url: str
    provider: str = "ollama"
    model: str = "llama3.1"
    api_key: str | None = None
    client_id: str | None = None


class IndexResponse(BaseModel):
    success: bool
    repo_id: str | None = None
    summary: dict[str, Any] | None = None
    error: str | None = None


class QueryRequest(BaseModel):
    query: str
    provider: str = "ollama"
    model: str | None = None
    reasoning_effort: Literal["low", "medium", "high", "xhigh", "max"] = "low"
    api_key: str | None = None
    repo_id: str | None = None


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict[str, Any]] = []
    trace: dict[str, Any] | None = None


class ModelsResponse(BaseModel):
    providers: dict[str, list[str]]
    ollama_reachable: bool = False
    ollama_error: str | None = None


def _safe_repo_path(repo_id: str) -> Path:
    path = (REPO_ROOT / repo_id).resolve()
    root = REPO_ROOT.resolve()
    if root not in path.parents and path != root:
        raise HTTPException(status_code=400, detail="Invalid repo_id")
    return path


def _safe_file_path(repo_id: str, rel_path: str) -> Path:
    repo_path = _safe_repo_path(repo_id)
    candidate = (repo_path / rel_path).resolve()
    if repo_path not in candidate.parents and candidate != repo_path:
        raise HTTPException(status_code=400, detail="Invalid file path")
    return candidate


@app.post("/api/index", response_model=IndexResponse)
async def index_repository(request: IndexRequest):
    client_id = request.client_id or str(uuid.uuid4())

    async def progress_callback(
        stage: str, message: str, progress: float = 0, elapsed: float | None = None
    ):
        await manager.send_message(
            client_id,
            {
                "type": "progress",
                "stage": stage,
                "message": message,
                "progress": progress,
                "elapsed": elapsed,
            },
        )

    try:
        result = await indexer.index(
            repo_url=request.repo_url,
            provider=request.provider,
            model=request.model,
            api_key=request.api_key,
            progress_callback=progress_callback,
        )

        await manager.send_message(
            client_id,
            {
                "type": "complete",
                "repo_id": result["repo_id"],
                "summary": result["summary"],
            },
        )

        return IndexResponse(
            success=True, repo_id=result["repo_id"], summary=result["summary"]
        )
    except Exception as e:
        await manager.send_message(client_id, {"type": "error", "message": str(e)})
        return IndexResponse(success=False, error=str(e))


@app.websocket("/ws/index")
async def websocket_index(websocket: WebSocket):
    client_id = websocket.query_params.get("client_id") or str(uuid.uuid4())
    await manager.connect(websocket, client_id)
    try:
        await websocket.send_json({"type": "connected", "client_id": client_id})
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(client_id)


@app.post("/api/query", response_model=QueryResponse)
async def query_repository(request: QueryRequest):
    if not request.repo_id:
        raise HTTPException(status_code=400, detail="repo_id required")

    try:
        from kernel_mind.generation.providers.factory import default_model_for_provider
        from kernel_mind.routing.classifier import QueryClassifier

        mode = QueryClassifier().classify(request.query)
        model = request.model or default_model_for_provider(request.provider)
        results, runtime = await retriever.retrieve(
            query=request.query,
            repo_id=request.repo_id,
            provider=request.provider,
            model=model,
            api_key=request.api_key,
            mode=mode,
        )

        results = await generator.fill_evidence_gaps(
            query=request.query,
            results=results,
            runtime=runtime,
            provider=request.provider,
            model=model,
            api_key=request.api_key,
            mode=mode,
        )

        from kernel_mind.routing.traces import build_reasoning_trace

        trace = build_reasoning_trace(
            results,
            graph=runtime.graph,
            chunk_lookup=runtime.chunk_lookup,
        )

        answer, included = await generator.generate_with_sources(
            query=request.query,
            results=results,
            provider=request.provider,
            model=model,
            api_key=request.api_key,
            runtime=runtime,
            mode=mode,
            reasoning_effort=request.reasoning_effort,
        )

        included_set = set(included)

        return QueryResponse(
            answer=answer,
            sources=[
                {
                    "fqn": r["fqn"],
                    "file": r["file"],
                    "lines": r["lines"],
                    "start_line": r.get("start_line"),
                    "end_line": r.get("end_line"),
                }
                for r in results
                # Only cite what the model actually saw: results dropped by
                # the context budget are not evidence for this answer.
                if r["fqn"] in included_set
            ],
            trace=trace,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/api/repos/{repo_id}/tree")
async def get_repo_tree(repo_id: str):
    runtime = retriever._get_runtime(repo_id)
    files: dict[str, list[dict]] = {}
    for chunk in runtime.chunks:
        files.setdefault(chunk.file_path, []).append(
            {
                "fqn": chunk.fqn,
                "name": chunk.name,
                "type": chunk.type,
                "start_line": chunk.start_line,
                "end_line": chunk.end_line,
            }
        )

    tree = [
        {
            "path": path,
            "chunks": sorted(chunks, key=lambda c: c["start_line"]),
        }
        for path, chunks in sorted(files.items())
    ]
    return {"repo_id": repo_id, "files": tree}


@app.get("/api/repos/{repo_id}/file")
async def get_repo_file(repo_id: str, path: str, start_line: int | None = None):
    file_path = _safe_file_path(repo_id, path)
    if not file_path.exists() or not file_path.is_file():
        # Fall back to concatenating chunk code if clone dir missing
        runtime = retriever._get_runtime(repo_id)
        chunks = [
            c for c in runtime.chunks if c.file_path == path
        ]
        if not chunks:
            raise HTTPException(status_code=404, detail="File not found")
        chunks = sorted(chunks, key=lambda c: c.start_line)
        content = "\n\n".join(
            f"# {c.fqn} (L{c.start_line}-{c.end_line})\n{c.code}" for c in chunks
        )
        return {
            "path": path,
            "content": content,
            "highlight_line": start_line,
            "source": "chunks",
        }

    content = file_path.read_text(encoding="utf-8", errors="replace")
    return {
        "path": path,
        "content": content,
        "highlight_line": start_line,
        "source": "disk",
    }


def _ollama_base_candidates() -> list[str]:
    import os

    primary = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    candidates = [primary]
    for alt in (
        "http://host.docker.internal:11434",
        "http://172.17.0.1:11434",
        "http://127.0.0.1:11434",
        "http://localhost:11434",
    ):
        if alt not in candidates:
            candidates.append(alt)
    return candidates


def _list_ollama_models() -> tuple[list[str], bool, str | None]:
    """Return (names, reachable, error). Never invents placeholder model names."""
    import os

    import ollama

    errors: list[str] = []
    for base_url in _ollama_base_candidates():
        try:
            client = ollama.Client(host=base_url)
            listed = client.list()
            models = (
                listed.get("models")
                if isinstance(listed, dict)
                else getattr(listed, "models", None)
            )
            if not models:
                return [], True, "Ollama models cannot be found (server has none pulled)"
            names: list[str] = []
            for item in models:
                name = (
                    item.get("name")
                    if isinstance(item, dict)
                    else getattr(item, "model", None) or getattr(item, "name", None)
                )
                if name:
                    names.append(name)
            if not names:
                return [], True, "Ollama models cannot be found (server has none pulled)"
            os.environ["OLLAMA_BASE_URL"] = base_url
            return names, True, None
        except Exception as exc:
            errors.append(f"{base_url} ({type(exc).__name__})")

    return (
        [],
        False,
        "Ollama models cannot be found. "
        "Start with: OLLAMA_HOST=0.0.0.0 ollama serve "
        f"— tried: {'; '.join(errors)}",
    )


@app.get("/api/models", response_model=ModelsResponse)
async def get_models():
    ollama_models, reachable, error = _list_ollama_models()
    return ModelsResponse(
        providers={
            "ollama": ollama_models,
            "openai": ["gpt-6-luna", "gpt-4o", "gpt-4o-mini", "gpt-3.5-turbo"],
            "sarvam": ["sarvam-105b"],
        },
        ollama_reachable=reachable,
        ollama_error=error,
    )


@app.get("/api/health")
async def health_check():
    return {"status": "healthy"}


frontend_dist = Path(__file__).resolve().parents[1] / "ui" / "dist"
if frontend_dist.exists():
    app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="static")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
