"""
Unit tests for the Graph class (NetworkX-based).
"""


from kernel_mind.db.models import CodeChunk, Graph, GraphEdge

# Test constants
TEST_WEIGHT_1 = 1.0
TEST_WEIGHT_1_5 = 1.5
TEST_WEIGHT_2 = 2.0
TEST_CONNECTIVITY_1 = 3.5
TEST_CONNECTIVITY_2 = 1.5
TEST_CONNECTIVITY_3 = 2.0


class TestGraph:
    """Tests for the Graph class."""

    def test_add_node_and_edge(self):
        """Test basic node and edge operations."""
        g = Graph()
        g.add_node("func1", node_type="function")
        g.add_node("func2", node_type="function")
        g.add_edge("func1", "func2", edge_type="call", weight=1.0)

        assert "func1" in g.nodes
        assert "func2" in g.nodes
        assert g.has_edge("func1", "func2")

        edge_data = g.get_edge_data("func1", "func2")
        assert edge_data["edge_type"] == "call"
        assert edge_data["weight"] == TEST_WEIGHT_1

    def test_add_node_from_chunk(self):
        """Test adding node from CodeChunk."""
        g = Graph()
        chunk = CodeChunk(
            id="test123",
            name="test_func",
            type="function",
            fqn="module.test_func",
            module="module",
            file_path="module.py",
            parent_fqn=None,
            code="def test_func(): pass",
            docstring="Test function",
            calls=["other_func"],
            imports={},
            start_line=1,
            end_line=2,
        )

        weighted_calls = [
            GraphEdge(target="other_func", edge_type="call", weight=TEST_WEIGHT_1),
        ]

        g.add_node_from_chunk(chunk, weighted_calls)

        assert "module.test_func" in g.nodes
        assert g.get_node_type("module.test_func") == "function"
        assert g.get_chunk("module.test_func") == chunk

        calls = g.get_calls("module.test_func")
        assert len(calls) == 1
        assert calls[0]["target"] == "other_func"
        assert calls[0]["edge_type"] == "call"

    def test_get_called_by(self):
        """Test getting reverse edges."""
        g = Graph()
        g.add_node("func1", node_type="function")
        g.add_node("func2", node_type="function")
        g.add_edge("func1", "func2", edge_type="call", weight=TEST_WEIGHT_1_5)

        called_by = g.get_called_by("func2")
        assert len(called_by) == 1
        assert called_by[0]["target"] == "func1"
        assert called_by[0]["weight"] == TEST_WEIGHT_1_5

    def test_compute_weighted_connectivity(self):
        """Test weighted connectivity calculation."""
        g = Graph()
        g.add_node("func1", node_type="function")
        g.add_node("func2", node_type="function")
        g.add_node("func3", node_type="function")

        g.add_edge("func1", "func2", edge_type="call", weight=TEST_WEIGHT_1)
        g.add_edge("func1", "func3", edge_type="call", weight=TEST_WEIGHT_2)
        g.add_edge("func2", "func1", edge_type="call", weight=0.5)

        # func1: out=3.0, in=0.5 -> 3.5
        assert g.compute_weighted_connectivity("func1") == TEST_CONNECTIVITY_1
        # func2: out=0.5, in=1.0 -> 1.5
        assert g.compute_weighted_connectivity("func2") == TEST_CONNECTIVITY_2
        # func3: out=0, in=2.0 -> 2.0
        assert g.compute_weighted_connectivity("func3") == TEST_CONNECTIVITY_3

    def test_get_degree(self):
        """Test degree calculation."""
        g = Graph()
        g.add_node("func1", node_type="function")
        g.add_node("func2", node_type="function")
        g.add_edge("func1", "func2", edge_type="call", weight=TEST_WEIGHT_1)

        assert g.get_degree("func1") == 1
        assert g.get_degree("func2") == 1

    def test_serialization(self):
        """Test serialization and deserialization."""
        g = Graph()
        g.add_node("func1", node_type="function")
        g.add_node("func2", node_type="function")
        g.add_edge("func1", "func2", edge_type="call", weight=TEST_WEIGHT_1_5)

        serialized = g.to_serializable()

        assert "func1" in serialized
        assert "func2" in serialized
        assert serialized["func1"]["node_type"] == "function"
        assert len(serialized["func1"]["calls"]) == 1
        assert serialized["func1"]["calls"][0]["target"] == "func2"
        assert serialized["func1"]["calls"][0]["weight"] == TEST_WEIGHT_1_5

    def test_deserialization(self):
        """Test deserialization from serialized format."""
        data = {
            "func1": {
                "node_type": "function",
                "calls": [
                    {"target": "func2", "edge_type": "call", "weight": TEST_WEIGHT_1_5}
                ],
                "called_by": [],
            },
            "func2": {
                "node_type": "function",
                "calls": [],
                "called_by": [
                    {"target": "func1", "edge_type": "call", "weight": TEST_WEIGHT_1_5}
                ],
            },
        }

        g = Graph.from_serializable(data)

        assert "func1" in g.nodes
        assert "func2" in g.nodes
        assert g.get_node_type("func1") == "function"
        assert g.get_node_type("func2") == "function"
        assert g.has_edge("func1", "func2")
        assert g.get_edge_data("func1", "func2")["weight"] == TEST_WEIGHT_1_5

    def test_missing_node(self):
        """Test behavior with missing nodes."""
        g = Graph()
        assert g.get_node_type("nonexistent") is None
        assert g.get_chunk("nonexistent") is None
        assert g.get_calls("nonexistent") == []
        assert g.get_called_by("nonexistent") == []
        assert g.compute_weighted_connectivity("nonexistent") == 0.0
        assert g.get_degree("nonexistent") == 0
