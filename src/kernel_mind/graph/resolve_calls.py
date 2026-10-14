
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


# =====================================================
# Resolve Calls
# =====================================================


def resolve_calls_for_chunk(
    chunk: CodeChunk,
    symbol_map: dict[str, list[str]],
) -> list[str]:

    resolved = []

    import_map = chunk.imports or {}

    for call in chunk.calls:
        name = call.split(".")[-1]

        # -----------------------------------
        # Prefer import map (handles crud.update_user etc.)
        # -----------------------------------

        if name in import_map:
            target = import_map[name]
            if target != chunk.fqn:
                resolved.append(target)
            continue

        if call in import_map:
            target = import_map[call]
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

    for chunk in chunks:
        chunk.calls = resolve_calls_for_chunk(
            chunk,
            symbol_map,
        )

    return chunks
