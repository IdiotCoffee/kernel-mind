# import json

from kernel_mind.db.models import CodeChunk, Graph


def serialize_chunk(chunk: CodeChunk) -> dict:
    return chunk.to_dict()


def deserialize_chunk(data: dict) -> CodeChunk:
    return CodeChunk(**data)


def serialize_graph(graph: Graph) -> dict:
    """Serialize a Graph instance to a dictionary."""
    return graph.to_serializable()


def deserialize_graph(data: dict) -> Graph:
    """Deserialize a dictionary to a Graph instance."""
    return Graph.from_serializable(data)
