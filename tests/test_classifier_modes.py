import pytest

from kernel_mind.routing.classifier import QueryClassifier
from kernel_mind.routing.modes import QueryMode


@pytest.mark.parametrize(
    "query",
    [
        "Can you explain the pipeline, step by step?",
        "Trace the execution path for a query",
    ],
)
def test_pipeline_and_execution_path_queries_use_workflow_mode(query):
    assert QueryClassifier().classify(query) == QueryMode.WORKFLOW
