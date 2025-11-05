"""
CLI module for the Employee Onboarding RAG System.
Provides command-line interface for interacting with the system.
"""

from .cli_interface import CLIInterface
from .interactive_mode import InteractiveMode

__all__ = ['CLIInterface', 'InteractiveMode']
