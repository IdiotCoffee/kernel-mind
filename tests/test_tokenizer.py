"""
Unit tests for the unified tokenizer.
"""

import pytest

from kernel_mind.retrieval.tokenizer import (
    LexicalTokenizer,
    TokenizerConfig,
    TokenizerMode,
    bm25_tokenize,
    create_tokenizer,
    tokenize,
)


class TestLexicalTokenizer:
    """Tests for the LexicalTokenizer class."""

    def test_basic_tokenize(self):
        """Test basic tokenization."""
        tokenizer = LexicalTokenizer()
        result = tokenizer.tokenize("getUserById")
        assert "get" in result
        assert "user" in result
        assert "by" in result
        assert "id" in result

    def test_snake_case(self):
        """Test snake_case splitting."""
        tokenizer = LexicalTokenizer()
        result = tokenizer.tokenize("get_user_by_id")
        assert "get" in result
        assert "user" in result
        assert "by" in result
        assert "id" in result

    def test_dotted_path(self):
        """Test dotted path handling."""
        tokenizer = LexicalTokenizer()
        result = tokenizer.tokenize("module.submodule.function")
        assert "module" in result
        assert "submodule" in result
        # "function" is now a stopword, so it won't appear with default config
        # assert "function" in result

    def test_stopword_removal(self):
        """Test stopword removal with BM25 config."""
        config = TokenizerConfig(remove_stopwords=True, min_token_length=2)
        tokenizer = LexicalTokenizer(config)
        result = tokenizer.tokenize("the getUserById function")
        assert "the" not in result
        assert "function" not in result  # stopword
        assert "user" in result
        assert "id" in result

    def test_min_token_length(self):
        """Test minimum token length filtering."""
        config = TokenizerConfig(min_token_length=3)
        tokenizer = LexicalTokenizer(config)
        result = tokenizer.tokenize("a ab abc")
        assert "a" not in result
        assert "ab" not in result
        assert "abc" in result

    def test_lowercase(self):
        """Test lowercase conversion."""
        config = TokenizerConfig(lowercase=True)
        tokenizer = LexicalTokenizer(config)
        result = tokenizer.tokenize("GET_USER_BY_ID")
        assert all(t.islower() for t in result)


class TestTokenizeFunctions:
    """Tests for backward-compatible tokenize functions."""

    def test_tokenize(self):
        """Test default tokenize function."""
        result = tokenize("getUserById.auth_token")
        assert "get" in result
        assert "user" in result
        assert "by" in result
        assert "id" in result
        assert "auth" in result
        assert "token" in result

    def test_bm25_tokenize(self):
        """Test BM25 tokenize function with stopwords."""
        result = bm25_tokenize("the getUserById function")
        assert "the" not in result
        assert "function" not in result
        assert "user" in result
        assert "id" in result


class TestTokenizerFactory:
    """Tests for the tokenizer factory."""

    def test_create_lexical(self):
        """Test creating lexical tokenizer via factory."""
        tokenizer = create_tokenizer(TokenizerMode.LEXICAL, remove_stopwords=True)
        assert isinstance(tokenizer, LexicalTokenizer)
        result = tokenizer.tokenize("the getUserById")
        assert "the" not in result

    def test_create_tree_sitter(self):
        """Test creating tree-sitter tokenizer via factory."""
        # This may fail if tree-sitter not installed, but shouldn't crash
        try:
            tokenizer = create_tokenizer(TokenizerMode.TREE_SITTER)
            # If it succeeds, it should be a TreeSitterTokenizer
            assert hasattr(tokenizer, "tokenize")
        except RuntimeError:
            # Expected if tree-sitter not available
            pass

    def test_invalid_mode(self):
        """Test invalid mode raises error."""
        with pytest.raises(TypeError):
            create_tokenizer("invalid_mode")


class TestTokenizerConfig:
    """Tests for TokenizerConfig."""

    DEFAULT_MIN_TOKEN_LENGTH = 2

    def test_default_config(self):
        """Test default configuration values."""
        config = TokenizerConfig()
        assert config.mode == TokenizerMode.LEXICAL
        assert config.remove_stopwords is True
        assert config.min_token_length == self.DEFAULT_MIN_TOKEN_LENGTH
        assert config.lowercase is True
        assert config.split_camel_case is True
        assert config.split_snake_case is True

    def test_custom_config(self):
        """Test custom configuration."""
        config = TokenizerConfig(
            mode=TokenizerMode.LEXICAL,
            remove_stopwords=False,
            min_token_length=1,
            lowercase=False,
        )
        assert config.remove_stopwords is False
        assert config.min_token_length == 1
        assert config.lowercase is False
