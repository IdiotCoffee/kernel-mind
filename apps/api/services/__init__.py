import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

ProgressCallback = Callable[[str, str, float, float | None], Awaitable[None] | None]


class RepositoryIndexer:
    def __init__(self):
        self.kernelmind_dir = ".kernelmind"

    async def index(
        self,
        repo_url: str,
        provider: str = "ollama",
        model: str = "llama3.1",
        api_key: str | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        from kernel_mind.download.load_repo import clone_repo
        from kernel_mind.graph.build_graph import build_graph
        from kernel_mind.indexing.build_repository import build_repository
        from kernel_mind.indexing.runtime_cache import clear_runtimes, set_runtime
        from kernel_mind.utils.device import get_device
        from kernel_mind.utils.tui_helpers import extract_repo_name, load_chunks

        started = time.perf_counter()
        stage_started = started

        async def _progress(stage: str, message: str, progress: float = 0):
            nonlocal stage_started
            now = time.perf_counter()
            elapsed = now - started
            stage_elapsed = now - stage_started
            stage_started = now
            line = f"{message} ({stage_elapsed:.1f}s, total {elapsed:.1f}s)"
            print(f"[{stage}] {line}")
            if progress_callback:
                result = progress_callback(stage, line, progress, elapsed)
                if hasattr(result, "__await__"):
                    await result

        repo_name = extract_repo_name(repo_url)
        cache_roots = (
            Path("repos"),
            Path(self.kernelmind_dir) / "repos",
        )

        await _progress("cleanup", "Removing all cached repositories and indexes...", 5)
        clear_runtimes()
        import shutil

        for cache_root in cache_roots:
            cache_root.mkdir(parents=True, exist_ok=True)
            for cached_repo in cache_root.iterdir():
                if cached_repo.is_dir() and not cached_repo.is_symlink():
                    shutil.rmtree(cached_repo)
                else:
                    cached_repo.unlink()

        await _progress("cloning", f"Cloning {repo_url}...", 15)
        repo_path = clone_repo(repo_url)

        await _progress("parsing", "Parsing Python files...", 25)
        chunks = load_chunks(repo_path)
        file_count = len({c.file_path for c in chunks})
        await _progress(
            "parsing",
            f"Extracted {len(chunks)} chunks from {file_count} files",
            35,
        )

        if not chunks:
            raise ValueError("No chunks extracted from repository")

        await _progress("graph", "Building call graph...", 45)
        graph = build_graph(chunks)
        await _progress(
            "graph",
            f"Graph ready: {len(graph.nodes)} nodes, {len(graph.edges)} edges",
            55,
        )

        device = get_device()
        await _progress("embedding", f"Building embeddings on {device}...", 65)
        await _progress("persisting", "Building BM25 index and saving artifacts...", 80)

        result = build_repository(
            repo_id=repo_name,
            chunks=chunks,
            graph=graph,
            device=device,
            embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        )

        set_runtime(repo_name, result["runtime"])

        total = time.perf_counter() - started
        summary = {
            **result["summary"],
            "repo_url": repo_url,
            "files": file_count,
            "graph_edges": len(graph.edges),
            "device": device,
            "elapsed_s": round(total, 2),
        }

        await _progress("complete", f"Indexing complete in {total:.1f}s", 100)

        return {"repo_id": repo_name, "summary": summary}


def format_result(r: dict, chunk) -> dict:
    """Shape a retrieval result for the API (sources, trace, generation)."""
    return {
        "fqn": chunk.fqn,
        "type": chunk.type,
        "file": chunk.file_path,
        "lines": f"{chunk.start_line}-{chunk.end_line}",
        "start_line": chunk.start_line,
        "end_line": chunk.end_line,
        "code": chunk.code[:1500],
        "docstring": chunk.docstring,
        "calls": chunk.calls,
        "score": r.get("final_score", r.get("score", 0)),
        "depth": r.get("depth", 0),
        "completion": r.get("completion", False),
        "completed_from": r.get("completed_from"),
        "requested": r.get("requested", False),
    }


class RetrievalService:
    def _get_runtime(self, repo_id: str):
        from kernel_mind.indexing.repository_runtime import RepositoryRuntime
        from kernel_mind.indexing.runtime_cache import get_runtime, set_runtime
        from kernel_mind.utils.device import get_device

        runtime = get_runtime(repo_id)
        if runtime is not None:
            return runtime

        runtime = RepositoryRuntime.load(repo_id, device=get_device())
        set_runtime(repo_id, runtime)
        return runtime

    async def retrieve(
        self,
        query: str,
        repo_id: str,
        provider: str = "ollama",
        model: str | None = None,
        api_key: str | None = None,
        mode=None,
    ):
        from kernel_mind.retrieval.pipeline import retrieve_context
        from kernel_mind.routing.executor import DEFAULT_RETRIEVAL_CONFIGS
        from kernel_mind.routing.modes import QueryMode

        runtime = self._get_runtime(repo_id)
        mode = mode or QueryMode.GENERAL_QA
        config = DEFAULT_RETRIEVAL_CONFIGS.get(
            mode, DEFAULT_RETRIEVAL_CONFIGS[QueryMode.GENERAL_QA]
        )

        results = retrieve_context(
            query=query,
            runtime=runtime,
            retrieval_top_k=config.retrieval_top_k,
            expansion_depth=config.expansion_depth,
            expansion_nodes=config.expansion_nodes,
            final_top_k=config.final_top_k,
        )

        formatted = [
            format_result(r, runtime.chunk_lookup[r["fqn"]])
            for r in results
            if r["fqn"] in runtime.chunk_lookup
        ]

        return formatted, runtime


class GenerationService:
    def __init__(self):
        self._providers: dict[tuple, object] = {}

    def _get_provider(self, provider: str, api_key: str | None, model: str):
        from kernel_mind.generation.providers.factory import ProviderFactory

        key = (provider, model, api_key or "")
        if key not in self._providers:
            self._providers[key] = ProviderFactory.create(
                provider, api_key=api_key, model=model
            )
        return self._providers[key]

    def _llm_call(self, provider: str, model: str, api_key: str | None, reasoning_effort: str):
        llm_provider = self._get_provider(provider, api_key, model)
        if provider == "openai" and model == "gpt-6-luna":
            return lambda prompt: llm_provider.generate(
                prompt=prompt, stream=False, reasoning_effort=reasoning_effort
            )
        return lambda prompt: llm_provider.generate(prompt=prompt, stream=False)

    async def fill_evidence_gaps(
        self,
        query: str,
        results: list,
        runtime,
        provider: str = "ollama",
        model: str | None = None,
        api_key: str | None = None,
        mode=None,
        reasoning_effort: str = "low",
    ) -> list:
        """Add graph neighbours the LLM needs before generating (see evidence_gaps)."""
        from kernel_mind.generation.evidence_gaps import fill_evidence_gaps
        from kernel_mind.generation.providers.factory import default_model_for_provider

        model = model or default_model_for_provider(provider)
        # The selection call only picks symbols; low effort is enough.
        llm_call = self._llm_call(provider, model, api_key, "low")
        augmented = fill_evidence_gaps(
            query=query,
            results=results,
            runtime=runtime,
            llm_call=llm_call,
            mode=mode,
        )
        return [
            item if not item.get("requested") else format_result(
                item, runtime.chunk_lookup[item["fqn"]]
            )
            for item in augmented
        ]

    async def generate(
        self,
        query: str,
        results: list,
        provider: str = "ollama",
        model: str | None = None,
        api_key: str | None = None,
        runtime=None,
        mode=None,
        reasoning_effort: str = "low",
    ) -> str:
        answer, _ = await self.generate_with_sources(
            query=query,
            results=results,
            provider=provider,
            model=model,
            api_key=api_key,
            runtime=runtime,
            mode=mode,
            reasoning_effort=reasoning_effort,
        )
        return answer

    async def generate_with_sources(
        self,
        query: str,
        results: list,
        provider: str = "ollama",
        model: str | None = None,
        api_key: str | None = None,
        runtime=None,
        mode=None,
        reasoning_effort: str = "low",
    ) -> tuple[str, list[str]]:
        """Generate an answer; also return the FQNs that made it into the prompt."""
        from kernel_mind.generation.context_builder import build_context_with_sources
        from kernel_mind.generation.prompt_loader import format_prompt
        from kernel_mind.generation.providers.factory import default_model_for_provider
        from kernel_mind.routing.confidence import compute_confidence
        from kernel_mind.routing.modes import QueryMode

        model = model or default_model_for_provider(provider)
        mode = mode or QueryMode.GENERAL_QA

        if runtime is None:

            class MockRuntime:
                def __init__(self, rows):
                    self.chunk_lookup = {
                        r["fqn"]: type("obj", (object,), r)() for r in rows
                    }

            runtime = MockRuntime(results)

        context, included = build_context_with_sources(
            results=results,
            runtime=runtime,
            mode=mode,
            evaluation_mode=False,
            query=query,
        )

        confidence = compute_confidence(results)

        prompt = format_prompt(
            mode=mode,
            query=query,
            context=context,
            confidence_label=confidence["label"],
            confidence_score=confidence["score"],
        )

        response = self._llm_call(provider, model, api_key, reasoning_effort)(prompt)

        if hasattr(response, "__iter__") and not isinstance(response, str):
            response = "".join(response)

        return response, included
