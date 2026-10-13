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
from typing import List, Set, Optional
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


# Default stopwords for code search
CODE_STOPWORDS: Set[str] = {
    "the", "a", "an", "is", "are", "of", "to", "in", "on", "for",
    "with", "by", "and", "or", "if", "else", "return", "true",
    "false", "none", "self", "cls", "def", "class", "import",
    "from", "as", "try", "except", "finally", "with", "while",
    "for", "in", "not", "is", "pass", "break", "continue",
    "yield", "lambda", "async", "await", "raise", "assert",
    "del", "global", "nonlocal", "match", "case", "type",
    "init", "str", "int", "float", "bool", "list", "dict",
    "set", "tuple", "len", "range", "enumerate", "zip",
    "map", "filter", "sorted", "reversed", "sum", "min",
    "max", "abs", "round", "print", "open", "close", "read",
    "write", "append", "extend", "insert", "remove", "pop",
    "clear", "copy", "get", "set", "add", "update", "delete",
    "create", "read", "update", "delete", "get", "list", "find",
    "filter", "search", "match", "group", "order", "limit",
    "offset", "count", "sum", "avg", "max", "min", "first",
    "last", "all", "any", "exists", "contains", "startswith",
    "endswith", "equals", "not", "and", "or", "null", "empty",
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
    SEPARATORS_PATTERN = re.compile(r"[._/\\()=:,\[\]{}<>+\-]")
    WHITESPACE_PATTERN = re.compile(r"\s+")
    
    def __init__(self, config: Optional[TokenizerConfig] = None):
        self.config = config or TokenizerConfig()
    
    def tokenize(self, text: str) -> List[str]:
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
        
        return tokens
    
    def tokenize_fqn(self, fqn: str) -> List[str]:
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
    from tree_sitter import Language, Parser
    import tree_sitter_python as tspython
    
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
        
        def __init__(self, config: Optional[TokenizerConfig] = None):
            self.config = config or TokenizerConfig()
            self.parser = Parser()
            self.parser.language = PY_LANGUAGE
            self._lexical = LexicalTokenizer(config)
        
        def tokenize(self, text: str) -> List[str]:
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
                
                return tokens
            except Exception:
                # Fallback to lexical tokenizer
                return self._lexical.tokenize(text)
        
        def _extract_tokens(self, node, source: str) -> List[str]:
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
        
        def tokenize_fqn(self, fqn: str) -> List[str]:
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
    """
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

# BM25 tokenizer (matches old retrieval/bm25.py tokenize() behavior)
_bm25_lexical = LexicalTokenizer(TokenizerConfig(
    remove_stopwords=True,
    min_token_length=2,
))


def tokenize(text: str) -> List[str]:
    """
    Backward-compatible tokenize function.
    
    Matches: retrieval/tokenize.py tokenize()
    """
    return _default_lexical.tokenize(text)


def bm25_tokenize(text: str) -> List[str]:
    """
    Backward-compatible BM25 tokenize function.
    
    Matches: retrieval/bm25.py tokenize()
    """
    return _bm25_lexical.tokenize(text)