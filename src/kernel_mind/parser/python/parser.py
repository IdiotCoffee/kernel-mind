import ast
from pathlib import Path

from kernel_mind.db.models import CodeChunk
from kernel_mind.download.scan_repo import get_module_name
from kernel_mind.parser.python.constants import (
    attach_local_constants,
    collect_module_constants,
)
from kernel_mind.parser.python.extract_classes import extract_classes
from kernel_mind.parser.python.extract_functions import (
    extract_functions,
    extract_referenced_bindings,
)
from kernel_mind.parser.python.extract_imports import extract_imports


def parse_python_file(
    path: str,
    repo_path: str,
    constants_registry: dict[str, dict[str, str]] | None = None,
) -> list[CodeChunk]:
    """Parse a Python file and extract code chunks (functions, classes, methods, and imports).

    Constants defined in the same module are attached to the chunks that read
    them. Pass ``constants_registry`` to also record this module's constants,
    so a repository-wide pass can attach constants imported from other modules.
    """
    with Path(path).open(encoding="utf-8") as f:
        source = f.read()

    try:
        tree = ast.parse(source)
    except Exception:
        return []

    imports = extract_imports(tree)
    module_name = get_module_name(repo_path, path)

    chunks: list[CodeChunk] = []

    chunks.extend(
        extract_functions(tree, source, module_name, path, repo_path, imports)
    )

    chunks.extend(extract_classes(tree, source, module_name, path, repo_path, imports))
    chunks.extend(
        extract_referenced_bindings(
            tree, source, module_name, path, repo_path, imports, chunks
        )
    )

    module_constants = collect_module_constants(tree, source)
    attach_local_constants(chunks, module_constants)
    if constants_registry is not None:
        constants_registry[module_name] = module_constants

    return chunks
