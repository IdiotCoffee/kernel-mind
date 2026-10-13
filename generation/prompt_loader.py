"""
Prompt template loader using LangChain's ChatPromptTemplate.

Loads YAML prompt templates and provides a unified interface.
"""

import os
from pathlib import Path
from typing import Dict, Optional

from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate

from routing.modes import QueryMode


class PromptTemplateRegistry:
    """Registry for loading and managing prompt templates."""
    
    _instance: Optional["PromptTemplateRegistry"] = None
    _templates: Dict[QueryMode, ChatPromptTemplate] = {}
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._load_templates()
        return cls._instance
    
    def _load_templates(self):
        """Load all prompt templates from the prompts directory."""
        prompts_dir = Path(__file__).parent / "prompts"
        
        mode_to_file = {
            QueryMode.WORKFLOW: "workflow.yaml",
            QueryMode.SYMBOL_LOOKUP: "symbol_lookup.yaml",
            QueryMode.EXISTENCE_CHECK: "existence_check.yaml",
            QueryMode.ARCHITECTURE: "architecture.yaml",
            QueryMode.GENERAL_QA: "general_qa.yaml",
        }
        
        for mode, filename in mode_to_file.items():
            filepath = prompts_dir / filename
            if filepath.exists():
                self._templates[mode] = self._load_template(filepath)
            else:
                raise FileNotFoundError(f"Prompt template not found: {filepath}")
    
    def _load_template(self, filepath: Path) -> ChatPromptTemplate:
        """Load a single YAML prompt template and convert to ChatPromptTemplate."""
        import yaml
        
        with open(filepath, "r") as f:
            data = yaml.safe_load(f)
        
        system_template = data.get("system_prompt", "")
        human_template = data.get("human_prompt", "")
        
        return ChatPromptTemplate.from_messages([
            SystemMessagePromptTemplate.from_template(system_template),
            HumanMessagePromptTemplate.from_template(human_template),
        ])
    
    def get_template(self, mode: QueryMode) -> ChatPromptTemplate:
        """Get a prompt template for the given query mode."""
        if mode not in self._templates:
            # Fallback to GENERAL_QA
            mode = QueryMode.GENERAL_QA
        return self._templates[mode]
    
    def format_prompt(self, mode: QueryMode, **kwargs) -> str:
        """Format a prompt for the given mode with the provided variables."""
        template = self.get_template(mode)
        return template.format(**kwargs)


# Global registry instance
prompt_registry = PromptTemplateRegistry()


def get_prompt_template(mode: QueryMode) -> ChatPromptTemplate:
    """Get a prompt template for the given query mode."""
    return prompt_registry.get_template(mode)


def format_prompt(mode: QueryMode, **kwargs) -> str:
    """Format a prompt for the given mode with the provided variables."""
    return prompt_registry.format_prompt(mode, **kwargs)