"""
Unified code-aware tokenizer using tree-sitter for parsing.

Replaces:
- retrieval/tokenize.py (simple regex tokenizer)
- retrieval/bm25.py tokenize() function (stopword-filtering tokenizer)

Provides:
- CodeTokenizer: tree-sitter based, language-aware tokenization
- LexicalTokenizer: lightweight regex fallback (for BM25, no tree-sitter deps at runtime)
"""

import re
from dataclasses import dataclass
from enum import Enum


class TokenizerMode(Enum):
    """Tokenizer operation modes."""
    LEXICAL = "lexical"      # Fast regex-based (BM25 default)
    TREE_SITTER = "tree_sitter"  # AST-aware (for semantic tasks)


@dataclass
class TokenizerConfig:
    """Configuration for tokenizer behavior."""
    mode: TokenizerMode = TokenizerMode.LEXICAL
    remove_stopwords: bool = True
    min_token_length: int = 2
    lowercase: bool = True
    split_camel_case: bool = True
    split_snake_case: bool = True
    keep_dotted_paths: bool = False  # If True, keeps module.path as single token
    stem: bool = False  # Reduce inflections so "reranking" matches "rerank"


# ---------------------------------------------------------
# Light stemming
#
# Natural-language questions use inflected words ("reranking",
# "expansion", "building") while symbols use base forms ("rerank",
# "expand_context", "build_context"). Without stemming those never
# match lexically. Porter would map expansion -> "expans" and expand ->
# "expand", so we use a small suffix stripper tuned for code vocabulary:
# what matters is that related forms land on the same token.
# ---------------------------------------------------------

_STEM_SUFFIXES: tuple[tuple[str, str], ...] = (
    ("ansion", "and"),   # expansion -> expand
    ("ension", "end"),   # extension -> extend
    ("ations", "at"),    # generations -> generat
    ("ation", "at"),     # generation -> generat
    ("ities", ""),
    ("ity", ""),
    ("ments", ""),
    ("ment", ""),
    ("ings", ""),
    ("ing", ""),         # reranking -> rerank, building -> build
    ("ions", ""),
    ("ion", ""),
    ("ers", ""),
    ("er", ""),          # reranker -> rerank, builder -> build
    ("ors", ""),
    ("or", ""),          # generator -> generat
    ("ies", "y"),        # queries -> query
    ("ed", ""),
    ("es", ""),
    ("als", ""),
    ("al", ""),          # retrieval -> retriev
    ("e", ""),           # generate -> generat, retrieve -> retriev
    ("s", ""),
)

_MIN_STEM_LENGTH = 3
_NO_DOUBLE_COLLAPSE = set("lsz")
_MIN_COLLAPSE_LENGTH = 4
_MIN_ED_TOKEN_LENGTH = 6


def stem_token(token: str) -> str:
    """Strip one inflectional/derivational suffix from a lowercase token."""
    if len(token) <= _MIN_STEM_LENGTH or not token.isalpha():
        return token

    for suffix, replacement in _STEM_SUFFIXES:
        if not token.endswith(suffix):
            continue
        if suffix == "s" and token.endswith(("ss", "us", "is")):
            continue
        # Short "-ed" words are usually roots (embed, seed, need), not past tense.
        if suffix == "ed" and len(token) < _MIN_ED_TOKEN_LENGTH:
            continue
        stem = token[: -len(suffix)] + replacement
        if len(stem) < _MIN_STEM_LENGTH:
            continue
        # embedding -> embedd -> embed, running -> runn -> run
        if (
            suffix in {"ing", "ed", "er", "ers", "ings"}
            and len(stem) >= _MIN_COLLAPSE_LENGTH
            and stem[-1] == stem[-2]
            and stem[-1] not in _NO_DOUBLE_COLLAPSE
            and stem[-1] not in "aeiou"
        ):
            stem = stem[:-1]
        return stem

    return token


# Default stopwords for code search
CODE_STOPWORDS: set[str] = {
    "the", "a", "an", "is", "are", "of", "to", "in", "on", "for",
    "with", "and", "or", "if", "else", "return", "true",
    "false", "none", "self", "cls", "def", "class", "import",
    "from", "as", "try", "except", "finally", "while",
    "not", "pass", "break", "continue",
    "yield", "lambda", "async", "await", "raise", "assert",
    "del", "global", "nonlocal", "match", "case", "type",
    "init", "str", "int", "float", "bool", "list", "dict",
    "set", "tuple", "len", "range", "enumerate", "zip",
    "map", "filter", "sorted", "reversed", "sum", "min",
    "max", "abs", "round", "print", "open", "close",
    "append", "extend", "insert", "pop",
    "clear", "copy", "function",
    "group", "order", "limit",
    "offset", "count", "avg", "first",
    "last", "all", "any", "exists", "contains", "startswith",
    "endswith", "equals", "null", "empty",
}


class LexicalTokenizer:
    """
    Fast regex-based tokenizer for code.

    Handles:
    - camelCase / PascalCase splitting
    - snake_case splitting
    - kebab-case splitting
    - dotted.paths (optional)
    - Symbol/punctuation separation
    - Stopword filtering
    """

    # Regex patterns
    CAMEL_CASE_PATTERN = re.compile(r"([a-z0-9])([A-Z])")
    SEPARATORS_PATTERN = re.compile(r"[._/\\()=:,;?!'\"`#@*%&|^~$\[\]{}<>+\-]")
    WHITESPACE_PATTERN = re.compile(r"\s+")

    def __init__(self, config: TokenizerConfig | None = None):
        self.config = config or TokenizerConfig()

    def tokenize(self, text: str) -> list[str]:
        """Tokenize text into code-aware tokens."""
        if not text:
            return []

        # 1. Split camelCase/PascalCase
        if self.config.split_camel_case:
            text = self.CAMEL_CASE_PATTERN.sub(r"\1 \2", text)

        # 2. Replace separators with spaces
        text = self.SEPARATORS_PATTERN.sub(" ", text)

        # 3. Normalize whitespace
        text = self.WHITESPACE_PATTERN.sub(" ", text)

        # 4. Split and filter
        tokens = text.strip().split()

        if self.config.lowercase:
            tokens = [t.lower() for t in tokens]

        # 5. Filter stopwords and short tokens
        if self.config.remove_stopwords:
            tokens = [
                t for t in tokens
                if t not in CODE_STOPWORDS and len(t) >= self.config.min_token_length
            ]
        else:
            tokens = [t for t in tokens if len(t) >= self.config.min_token_length]

        if self.config.stem:
            tokens = [stem_token(t) for t in tokens]

        return tokens

    def tokenize_fqn(self, fqn: str) -> list[str]:
        """Tokenize a fully-qualified name preserving semantic boundaries."""
        # For FQNs, we want to keep module.path as separate tokens
        # but split the final symbol
        parts = fqn.split(".")
        tokens = []
        for part in parts[:-1]:
            tokens.extend(self.tokenize(part))
        # Last part is the actual symbol - tokenize more aggressively
        tokens.extend(self.tokenize(parts[-1]))
        return tokens


# ============================================================
# Tree-Sitter Tokenizer (Optional - requires tree-sitter deps)
# ============================================================

try:
    import tree_sitter_python as tspython
    from tree_sitter import Language, Parser

    TREE_SITTER_AVAILABLE = True

    PY_LANGUAGE = Language(tspython.language())

    class TreeSitterTokenizer:
        """
        AST-aware tokenizer using tree-sitter.

        Extracts:
        - Identifiers (variable names, function names, class names)
        - Keywords (control flow, definitions)
        - Literals (strings, numbers)
        - Operators
        - Comments (optional)

        Provides semantic tokenization that understands code structure.
        """

        # Node types to extract as tokens
        TOKEN_NODE_TYPES = {
            "identifier",
            "function_definition",
            "class_definition",
            "call",
            "attribute",
            "string",
            "integer",
            "float",
            "comment",
        }

        # Node types to skip (structural)
        SKIP_NODE_TYPES = {
            "block", "suite", "module", "expression_statement",
            "if_statement", "for_statement", "while_statement",
            "try_statement", "with_statement", "function_definition",
            "class_definition", "import_statement", "import_from_statement",
        }

        def __init__(self, config: TokenizerConfig | None = None):
            self.config = config or TokenizerConfig()
            self.parser = Parser()
            self.parser.language = PY_LANGUAGE
            self._lexical = LexicalTokenizer(config)

        def tokenize(self, text: str) -> list[str]:
            """Tokenize using tree-sitter AST, fallback to lexical."""
            if not text or not text.strip():
                return []

            try:
                tree = self.parser.parse(text.encode("utf-8"))
                tokens = self._extract_tokens(tree.root_node, text)

                if self.config.lowercase:
                    tokens = [t.lower() for t in tokens]

                if self.config.remove_stopwords:
                    tokens = [
                        t for t in tokens
                        if t not in CODE_STOPWORDS and len(t) >= self.config.min_token_length
                    ]
                else:
                    tokens = [t for t in tokens if len(t) >= self.config.min_token_length]

            except Exception:
                # Fallback to lexical tokenizer
                return self._lexical.tokenize(text)
            else:
                return tokens

        def _extract_tokens(self, node, source: str) -> list[str]:
            """Recursively extract tokens from AST nodes."""
            tokens = []

            if node.type in self.TOKEN_NODE_TYPES:
                # Get the text for this node
                node_text = source[node.start_byte:node.end_byte]
                if node_text.strip():
                    # Further split camelCase/snake_case for identifiers
                    if node.type == "identifier" and self.config.split_camel_case:
                        tokens.extend(self._lexical.tokenize(node_text))
                    else:
                        tokens.append(node_text)

            # Recurse into children
            for child in node.children:
                tokens.extend(self._extract_tokens(child, source))

            return tokens

        def tokenize_fqn(self, fqn: str) -> list[str]:
            """Tokenize FQN using lexical tokenizer (tree-sitter not needed for FQNs)."""
            return self._lexical.tokenize_fqn(fqn)

except ImportError:
    TREE_SITTER_AVAILABLE = False
    TreeSitterTokenizer = None  # type: ignore


# ============================================================
# Factory Function
# ============================================================

def create_tokenizer(
    mode: TokenizerMode = TokenizerMode.LEXICAL,
    **kwargs
) -> LexicalTokenizer | TreeSitterTokenizer:
    """
    Factory function to create tokenizer instance.

    Args:
        mode: TokenizerMode.LEXICAL or TokenizerMode.TREE_SITTER
        **kwargs: Additional config options (remove_stopwords, min_token_length, etc.)

    Returns:
        Tokenizer instance

    Raises:
        ValueError: If mode is not a valid TokenizerMode
        RuntimeError: If TREE_SITTER mode requested but not available
    """
    if not isinstance(mode, TokenizerMode):
        raise TypeError(
            f"Invalid mode: {mode}. Must be a TokenizerMode enum value."
        )

    config = TokenizerConfig(mode=mode, **kwargs)

    if mode == TokenizerMode.TREE_SITTER:
        if not TREE_SITTER_AVAILABLE:
            raise RuntimeError(
                "tree-sitter not available. Install: pip install tree-sitter tree-sitter-python"
            )
        return TreeSitterTokenizer(config)

    return LexicalTokenizer(config)


# ============================================================
# Default Instances (for backward compatibility)
# ============================================================

# Default lexical tokenizer (matches old retrieval/tokenize.py behavior)
_default_lexical = LexicalTokenizer(TokenizerConfig(
    remove_stopwords=False,  # Old tokenize.py didn't filter stopwords
    min_token_length=1,
))

# BM25 tokenizer: stopword-filtered and stemmed. Stemming changes the
# indexed vocabulary, so repositories must be re-indexed after upgrading.
_bm25_lexical = LexicalTokenizer(TokenizerConfig(
    remove_stopwords=True,
    min_token_length=2,
    stem=True,
))

# Matching tokenizer for query <-> symbol-name overlap scoring.
# Stopwords are removed so "the"/"from"/"and" never count as overlap,
# and tokens are stemmed so "reranking" matches "rerank".
_match_lexical = LexicalTokenizer(TokenizerConfig(
    remove_stopwords=True,
    min_token_length=2,
    stem=True,
))


def tokenize(text: str) -> list[str]:
    """
    Backward-compatible tokenize function.

    Matches: retrieval/tokenize.py tokenize()
    """
    return _default_lexical.tokenize(text)


def bm25_tokenize(text: str) -> list[str]:
    """
    Backward-compatible BM25 tokenize function.

    Matches: retrieval/bm25.py tokenize()
    """
    return _bm25_lexical.tokenize(text)


def match_tokenize(text: str) -> list[str]:
    """Tokenize for query/symbol overlap scoring (stopword-free, stemmed)."""
    return _match_lexical.tokenize(text)
