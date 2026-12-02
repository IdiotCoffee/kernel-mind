from dataclasses import asdict, dataclass, field

import networkx as nx


@dataclass
class CodeChunk:
    id: str

    name: str
    type: str

    fqn: str
    module: str
    file_path: str

    parent_fqn: str | None

    code: str
    docstring: str | None

    calls: list[str]
    imports: dict[str, str]

    start_line: int
    end_line: int

    # Module-level constants this chunk reads: name -> assignment source.
    # Defaulted so indexes saved before this field existed still load.
    constants: dict[str, str] = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


@dataclass
class GraphEdge:
    target: str

    edge_type: str = "call"

    weight: float = 1.0


@dataclass
class GraphNode:
    fqn: str
    node_type: str

    calls: list[GraphEdge] = field(default_factory=list)

    called_by: list[GraphEdge] = field(default_factory=list)


class Graph(nx.DiGraph):
    """
    NetworkX DiGraph wrapper for code call graph.

    Nodes: fqn (str)
    Node attributes: node_type (str), chunk (CodeChunk)
    Edges: caller_fqn -> callee_fqn
    Edge attributes: edge_type (str), weight (float)
    """

    def add_node_from_chunk(self, chunk: CodeChunk, weighted_calls: list[GraphEdge] = None):
        """Add a node with its chunk data and optional pre-computed weighted calls."""
        self.add_node(chunk.fqn, node_type=chunk.type, chunk=chunk)

        if weighted_calls:
            for edge in weighted_calls:
                self.add_edge(chunk.fqn, edge.target, edge_type=edge.edge_type, weight=edge.weight)

    def get_node_type(self, fqn: str) -> str | None:
        """Get node type for a FQN."""
        return self.nodes[fqn].get("node_type") if fqn in self.nodes else None

    def get_chunk(self, fqn: str) -> CodeChunk | None:
        """Get CodeChunk for a FQN."""
        return self.nodes[fqn].get("chunk") if fqn in self.nodes else None

    def get_calls(self, fqn: str) -> list[dict]:
        """Get outgoing call edges for a node."""
        if fqn not in self.nodes:
            return []
        return [
            {"target": target, "edge_type": data.get("edge_type", "call"), "weight": data.get("weight", 1.0)}
            for _, target, data in self.out_edges(fqn, data=True)
        ]

    def get_called_by(self, fqn: str) -> list[dict]:
        """Get incoming call edges for a node."""
        if fqn not in self.nodes:
            return []
        return [
            {"target": source, "edge_type": data.get("edge_type", "call"), "weight": data.get("weight", 1.0)}
            for source, _, data in self.in_edges(fqn, data=True)
        ]

    def compute_weighted_connectivity(self, fqn: str) -> float:
        """Compute weighted connectivity (outgoing + incoming edge weights)."""
        if fqn not in self.nodes:
            return 0.0
        outgoing = sum(data.get("weight", 1.0) for _, _, data in self.out_edges(fqn, data=True))
        incoming = sum(data.get("weight", 1.0) for _, _, data in self.in_edges(fqn, data=True))
        return outgoing + incoming

    def get_degree(self, fqn: str) -> int:
        """Get total degree (in + out)."""
        if fqn not in self.nodes:
            return 0
        return self.in_degree(fqn) + self.out_degree(fqn)

    def to_serializable(self) -> dict:
        """Convert to serializable format for persistence."""
        nodes = {}
        for fqn, data in self.nodes(data=True):
            nodes[fqn] = {
                "node_type": data.get("node_type"),
                "calls": self.get_calls(fqn),
                "called_by": self.get_called_by(fqn),
            }
        return nodes

    @classmethod
    def from_serializable(cls, data: dict) -> "Graph":
        """Create Graph from serializable format."""
        g = cls()
        for fqn, node_data in data.items():
            g.add_node(fqn, node_type=node_data.get("node_type"))
            for edge in node_data.get("calls", []):
                g.add_edge(fqn, edge["target"], edge_type=edge.get("edge_type", "call"), weight=edge.get("weight", 1.0))
        return g


@dataclass
class RankedChunk:
    chunk_id: str

    embedding_score: float = 0.0
    bm25_score: float = 0.0
    symbol_score: float = 0.0
    graph_score: float = 0.0

    final_score: float = 0.0

    metadata: dict = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)
