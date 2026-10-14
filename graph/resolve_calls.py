
from db.models import CodeChunk

# =====================================================
# Symbol Map
# =====================================================


def build_symbol_map(
    chunks: list[CodeChunk],
) -> dict[str, str]:
    """
    Maps:

        authenticate
            ->
        backend.app.crud.authenticate
    """

    symbol_map = {}

    for chunk in chunks:
        symbol_map[chunk.name] = chunk.fqn

    return symbol_map


# =====================================================
# Resolve Calls
# =====================================================


def resolve_calls_for_chunk(
    chunk: CodeChunk,
    symbol_map: dict[str, str],
) -> list[str]:

    resolved = []

    import_map = chunk.imports or {}

    for call in chunk.calls:
        name = call.split(".")[-1]

        # -----------------------------------
        # Local symbol resolution
        # -----------------------------------

        if name in symbol_map:
            resolved.append(symbol_map[name])

            continue

        # -----------------------------------
        # Import resolution
        # -----------------------------------

        if name in import_map:
            resolved.append(import_map[name])

            continue

        # -----------------------------------
        # Fallback
        # -----------------------------------

        resolved.append(call)

    return list(set(resolved))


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
