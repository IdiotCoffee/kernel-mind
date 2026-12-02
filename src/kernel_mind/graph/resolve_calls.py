
from kernel_mind.db.models import CodeChunk

# =====================================================
# Symbol Map
# =====================================================


def build_symbol_map(
    chunks: list[CodeChunk],
) -> dict[str, list[str]]:
    """
    Maps short names to all matching FQNs.

        authenticate
            ->
        [backend.app.crud.authenticate, ...]
    """

    symbol_map: dict[str, list[str]] = {}

    for chunk in chunks:
        symbol_map.setdefault(chunk.name, []).append(chunk.fqn)

    return symbol_map


def build_suffix_index(
    chunks: list[CodeChunk],
) -> dict[str, list[str]]:
    """
    Maps every dotted suffix of an FQN (of 2+ parts) to the FQNs ending in it.

    Imports name modules by their import path ("kernel_mind.retrieval.expand")
    while chunk FQNs come from file paths, which may carry a source-root
    prefix ("src.kernel_mind.retrieval.expand", "backend.app.crud"). The
    suffix index lets an import target find its indexed symbol.
    """

    index: dict[str, list[str]] = {}

    for chunk in chunks:
        parts = chunk.fqn.split(".")
        for start in range(1, len(parts) - 1):
            index.setdefault(".".join(parts[start:]), []).append(chunk.fqn)

    return index


def canonicalize_target(
    target: str,
    known_fqns: set[str] | None,
    suffix_index: dict[str, list[str]] | None,
) -> str:
    """Map an import-path target to the indexed FQN it refers to, if unique."""
    if not known_fqns or target in known_fqns or not suffix_index:
        return target

    matches = suffix_index.get(target, [])
    if len(matches) == 1:
        return matches[0]

    return target


# =====================================================
# Resolve Calls
# =====================================================


def resolve_calls_for_chunk(
    chunk: CodeChunk,
    symbol_map: dict[str, list[str]],
    known_fqns: set[str] | None = None,
    suffix_index: dict[str, list[str]] | None = None,
) -> list[str]:

    resolved = []

    import_map = chunk.imports or {}

    for call in chunk.calls:
        name = call.split(".")[-1]

        # -----------------------------------
        # Prefer import map (handles crud.update_user etc.)
        # -----------------------------------

        if name in import_map:
            target = canonicalize_target(import_map[name], known_fqns, suffix_index)
            if target != chunk.fqn:
                resolved.append(target)
            continue

        if call in import_map:
            target = canonicalize_target(import_map[call], known_fqns, suffix_index)
            if target != chunk.fqn:
                resolved.append(target)
            continue

        # -----------------------------------
        # Local / global symbol resolution
        # Prefer same-module match; never self-edge
        # -----------------------------------

        candidates = symbol_map.get(name, [])
        same_module = [fqn for fqn in candidates if fqn.rsplit(".", 1)[0] == chunk.module]
        pick_from = same_module or candidates

        chosen = None
        for fqn in pick_from:
            if fqn != chunk.fqn:
                chosen = fqn
                break

        if chosen:
            resolved.append(chosen)
            continue

        # -----------------------------------
        # Fallback (unresolved external / builtin)
        # -----------------------------------

        if call != chunk.fqn and name != chunk.name:
            resolved.append(call)

    # Preserve order, drop dupes
    seen = set()
    unique = []
    for item in resolved:
        if item in seen:
            continue
        seen.add(item)
        unique.append(item)

    return unique


# =====================================================
# Resolve All Chunks
# =====================================================


def resolve_all_calls(
    chunks: list[CodeChunk],
):

    symbol_map = build_symbol_map(chunks)
    known_fqns = {chunk.fqn for chunk in chunks}
    suffix_index = build_suffix_index(chunks)

    for chunk in chunks:
        chunk.calls = resolve_calls_for_chunk(
            chunk,
            symbol_map,
            known_fqns=known_fqns,
            suffix_index=suffix_index,
        )

    return chunks
