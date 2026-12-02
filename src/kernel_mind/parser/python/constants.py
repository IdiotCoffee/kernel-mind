"""
Module-level constants referenced by code chunks.

Functions often read tuning values defined at module level
(``RERANKER_CODE_CHARS = 900``) or imported from a settings module
(``from .finetuning import PROPAGATION_WEIGHT``). Those assignments are not
chunks of their own, so without this the LLM sees the name but never the
value. Each function/method/class chunk gets a ``constants`` map of
name -> assignment source for the constants it references.
"""

import ast
import re

from kernel_mind.db.models import CodeChunk

MAX_CONSTANT_CHARS = 240
MAX_CONSTANT_LINES = 3
MAX_CONSTANTS_PER_CHUNK = 12

_IDENTIFIER = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_ATTACH_TYPES = {"function", "method", "class"}


def collect_module_constants(tree: ast.Module, source: str) -> dict[str, str]:
    """Short top-level assignments of a module: name -> source text."""
    constants: dict[str, str] = {}

    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets = [node.target]
        else:
            continue

        segment = ast.get_source_segment(source, node)
        if not segment:
            continue
        if len(segment) > MAX_CONSTANT_CHARS or segment.count("\n") >= MAX_CONSTANT_LINES:
            continue

        for target in targets:
            if isinstance(target, ast.Name):
                constants[target.id] = segment

    return constants


def _referenced_names(chunk: CodeChunk) -> list[str]:
    seen: list[str] = []
    for name in _IDENTIFIER.findall(chunk.code or ""):
        if name != chunk.name and name not in seen:
            seen.append(name)
    return seen


def attach_local_constants(chunks: list[CodeChunk], constants: dict[str, str]) -> None:
    """Attach constants defined in the chunks' own module."""
    if not constants:
        return

    for chunk in chunks:
        if chunk.type not in _ATTACH_TYPES:
            continue
        for name in _referenced_names(chunk):
            if len(chunk.constants) >= MAX_CONSTANTS_PER_CHUNK:
                break
            if name in constants:
                chunk.constants[name] = constants[name]


def _resolve_module(module: str, registry: dict[str, dict[str, str]]) -> dict[str, str] | None:
    """Find a module's constants, tolerating source-root prefixes (src.pkg vs pkg)."""
    if module in registry:
        return registry[module]

    matches = [name for name in registry if name.endswith("." + module)]
    if len(matches) == 1:
        return registry[matches[0]]
    return None


def attach_imported_constants(
    chunks: list[CodeChunk],
    registry: dict[str, dict[str, str]],
) -> None:
    """Attach constants a chunk imports from other modules of the repository."""
    for chunk in chunks:
        if chunk.type not in _ATTACH_TYPES or not chunk.imports:
            continue

        for name in _referenced_names(chunk):
            if len(chunk.constants) >= MAX_CONSTANTS_PER_CHUNK:
                break
            if name in chunk.constants or name not in chunk.imports:
                continue

            target = chunk.imports[name]
            if "." not in target:
                continue
            module, attribute = target.rsplit(".", 1)
            module_constants = _resolve_module(module, registry)
            if module_constants and attribute in module_constants:
                chunk.constants[name] = f"{module_constants[attribute]}  # from {module}"
