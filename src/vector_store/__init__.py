"""
Vector store module for the Employee Onboarding RAG System.
Handles vector database operations and embedding generation.
"""

from .embedding_generator import EmbeddingGenerator
from .vector_database import VectorDatabase
from .vector_store_manager import VectorStoreManager

__all__ = ['EmbeddingGenerator', 'VectorDatabase', 'VectorStoreManager']
