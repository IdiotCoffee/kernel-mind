from dataclasses import dataclass

from kernel_mind.generation.answer_generator import AnswerGenerator
from kernel_mind.retrieval.pipeline import retrieve_context
from kernel_mind.routing.confidence import compute_confidence
from kernel_mind.routing.modes import QueryMode
from kernel_mind.routing.traces import build_reasoning_trace


@dataclass
class RetrievalConfig:
    """Configuration for retrieval parameters per query mode."""
    retrieval_top_k: int
    expansion_depth: int
    expansion_nodes: int
    final_top_k: int


# Default retrieval configs per mode
DEFAULT_RETRIEVAL_CONFIGS = {
    QueryMode.WORKFLOW: RetrievalConfig(
        retrieval_top_k=8,
        expansion_depth=3,
        expansion_nodes=35,
        final_top_k=15,
    ),
    QueryMode.SYMBOL_LOOKUP: RetrievalConfig(
        retrieval_top_k=5,
        expansion_depth=1,
        expansion_nodes=10,
        final_top_k=5,
    ),
    QueryMode.ARCHITECTURE: RetrievalConfig(
        retrieval_top_k=10,
        expansion_depth=2,
        expansion_nodes=40,
        final_top_k=20,
    ),
    QueryMode.EXISTENCE_CHECK: RetrievalConfig(
        retrieval_top_k=10,
        expansion_depth=2,
        expansion_nodes=25,
        final_top_k=10,
    ),
    QueryMode.GENERAL_QA: RetrievalConfig(
        retrieval_top_k=7,
        expansion_depth=2,
        expansion_nodes=20,
        final_top_k=10,
    ),
}


class QueryExecutor:
    """
    Central orchestration layer.

    Responsible for:
    - routing execution behavior
    - retrieval strategy selection
    - synthesis mode selection
    """

    def __init__(
        self,
        runtime,
        provider,
        retrieval_configs: dict = None,
    ):

        self.runtime = runtime

        self.answer_generator = AnswerGenerator(
            provider=provider,
        )

        self.retrieval_configs = retrieval_configs or DEFAULT_RETRIEVAL_CONFIGS

    # =====================================================
    # Execute Query
    # =====================================================
    def execute(
        self,
        query: str,
        mode: QueryMode,
        stream: bool = True,
    ):
        """
        Execute a query with the given mode.

        Args:
            query: User query string
            mode: QueryMode for routing
            stream: Whether to stream the response (default: True)

        Returns:
            Dict with results, confidence, trace, and response (if stream=False)
            or prints the response (if stream=True)
        """

        # =================================================
        # CHAT MODE
        # =================================================

        if mode == QueryMode.CHAT:
            print("Hello! Ask me questions about the repository.\n")
            return

        # Get retrieval config for this mode
        config = self.retrieval_configs.get(mode, DEFAULT_RETRIEVAL_CONFIGS[QueryMode.GENERAL_QA])

        # Retrieve context
        results = retrieve_context(
            query=query,
            runtime=self.runtime,
            retrieval_top_k=config.retrieval_top_k,
            expansion_depth=config.expansion_depth,
            expansion_nodes=config.expansion_nodes,
            final_top_k=config.final_top_k,
        )

        # Compute confidence and trace
        confidence = compute_confidence(results)
        trace = build_reasoning_trace(
            results,
            graph=self.runtime.graph,
            chunk_lookup=self.runtime.chunk_lookup,
        )

        # Stream or return
        if stream:
            self._stream_response(query, results, mode, confidence, trace)
        else:
            return self._generate_response(query, results, mode, confidence, trace)

    def _stream_response(
        self,
        query: str,
        results,
        mode: QueryMode,
        confidence: dict,
        trace,
    ):
        """Print streaming response to console."""

        print(f"\nGenerating {mode.value} response...\n")
        print(f"[CONFIDENCE] {confidence['label']} ({confidence['score']})\n")

        nodes = trace.get("nodes", []) if isinstance(trace, dict) else (trace or [])
        edges = trace.get("edges", []) if isinstance(trace, dict) else []
        if nodes:
            print(f"[REASONING TRACE] {len(nodes)} nodes, {len(edges)} edges\n")
            for node in nodes:
                short = node["fqn"].split(".")[-1]
                print(f"  d{node.get('depth', 0)} {short}")
            for edge in edges:
                print(
                    f"  {edge['source'].split('.')[-1]} -> {edge['target'].split('.')[-1]}"
                )
            print()

        stream = self.answer_generator.generate(
            query=query,
            results=results,
            runtime=self.runtime,
            stream=True,
            mode=mode,
            confidence=confidence,
        )

        for token in stream:
            print(token, end="", flush=True)

        print("\n")

    def _generate_response(
        self,
        query: str,
        results,
        mode: QueryMode,
        confidence: dict,
        trace: list,
    ) -> dict:
        """Generate response and return as dict (for API/web usage)."""
        stream = self.answer_generator.generate(
            query=query,
            results=results,
            runtime=self.runtime,
            stream=False,
            mode=mode,
            confidence=confidence,
        )

        # If stream is a generator, consume it
        if hasattr(stream, "__iter__") and not isinstance(stream, str):
            response = "".join(stream)
        else:
            response = stream

        return {
            "results": results,
            "confidence": confidence,
            "trace": trace,
            "response": response,
        }
