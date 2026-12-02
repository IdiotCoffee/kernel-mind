import ast
from pathlib import Path

from kernel_mind.db.models import CodeChunk
from kernel_mind.utils.parser_utils import extract_calls, generate_id


def extract_functions(
    tree: ast.Module,
    source: str,
    module_name: str,
    path: str,
    repo_path: str,
    imports: dict[str, str],
) -> list[CodeChunk]:
    """Extract function definitions from the AST tree."""
    chunks: list[CodeChunk] = []

    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            code = ast.get_source_segment(source, node)
            if not code:
                continue

            fqn = f"{module_name}.{node.name}"
            calls = extract_calls(node)

            chunks.append(
                CodeChunk(
                    id=generate_id(fqn),
                    name=node.name,
                    type="function",
                    fqn=fqn,
                    module=module_name,
                    # file_path=path,
                    file_path=str(Path(path).relative_to(repo_path)),
                    parent_fqn=None,
                    code=code,
                    docstring=ast.get_docstring(node),
                    calls=calls,
                    imports=imports,
                    start_line=node.lineno,
                    end_line=node.end_lineno or node.lineno,
                )
            )

    return chunks


def extract_referenced_bindings(
    tree: ast.Module,
    source: str,
    module_name: str,
    path: str,
    repo_path: str,
    imports: dict[str, str],
    chunks: list[CodeChunk],
) -> list[CodeChunk]:
    """Extract simple module aliases referenced by functions or methods.

    These bindings often name imported callables (for example,
    ``umr_sum = um.add.reduce``) and are otherwise invisible to the call graph.
    """
    referenced_names = {call for chunk in chunks for call in chunk.calls}
    bindings = []

    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            continue

        if not isinstance(node.value, (ast.Attribute, ast.Name)):
            continue

        for target in targets:
            if not isinstance(target, ast.Name) or target.id not in referenced_names:
                continue

            fqn = f"{module_name}.{target.id}"
            code = ast.get_source_segment(source, node)
            if not code:
                continue

            bindings.append(
                CodeChunk(
                    id=generate_id(fqn),
                    name=target.id,
                    type="binding",
                    fqn=fqn,
                    module=module_name,
                    file_path=str(Path(path).relative_to(repo_path)),
                    parent_fqn=None,
                    code=code,
                    docstring=None,
                    calls=[],
                    imports=imports,
                    start_line=node.lineno,
                    end_line=node.end_lineno or node.lineno,
                )
            )

    return bindings
