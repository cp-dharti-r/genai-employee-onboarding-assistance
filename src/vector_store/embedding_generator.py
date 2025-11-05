"""
Embedding generator for converting text to vector representations.
Supports multiple embedding models and providers.
"""

import logging
from typing import List, Dict, Any, Optional
import numpy as np

# Embedding libraries
from sentence_transformers import SentenceTransformer
import openai
from langchain.embeddings import OpenAIEmbeddings, HuggingFaceEmbeddings

logger = logging.getLogger(__name__)


class EmbeddingGenerator:
    """Generates embeddings for text using various models."""
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", 
                 provider: str = "sentence_transformers"):
        """
        Initialize embedding generator.
        
        Args:
            model_name: Name of the embedding model
            provider: Provider for embeddings ('sentence_transformers', 'openai', 'huggingface')
        """
        self.model_name = model_name
        self.provider = provider
        self.model = None
        self.embeddings = None
        
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the embedding model."""
        try:
            if self.provider == "sentence_transformers":
                self.model = SentenceTransformer(self.model_name)
                logger.info(f"Initialized SentenceTransformer model: {self.model_name}")
                
            elif self.provider == "openai":
                self.embeddings = OpenAIEmbeddings(
                    model=self.model_name,
                    openai_api_key=openai.api_key
                )
                logger.info(f"Initialized OpenAI embeddings: {self.model_name}")
                
            elif self.provider == "huggingface":
                self.embeddings = HuggingFaceEmbeddings(
                    model_name=self.model_name
                )
                logger.info(f"Initialized HuggingFace embeddings: {self.model_name}")
                
            else:
                raise ValueError(f"Unsupported provider: {self.provider}")
                
        except Exception as e:
            logger.error(f"Error initializing embedding model: {str(e)}")
            raise
    
    def generate_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for a single text.
        
        Args:
            text: Input text
            
        Returns:
            List of embedding values
        """
        try:
            if self.provider == "sentence_transformers":
                embedding = self.model.encode(text, convert_to_tensor=False)
                return embedding.tolist()
            
            elif self.provider in ["openai", "huggingface"]:
                embedding = self.embeddings.embed_query(text)
                return embedding
            
            else:
                raise ValueError(f"Unsupported provider: {self.provider}")
                
        except Exception as e:
            logger.error(f"Error generating embedding: {str(e)}")
            raise
    
    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple texts.
        
        Args:
            texts: List of input texts
            
        Returns:
            List of embedding vectors
        """
        try:
            if self.provider == "sentence_transformers":
                embeddings = self.model.encode(texts, convert_to_tensor=False)
                return embeddings.tolist()
            
            elif self.provider in ["openai", "huggingface"]:
                embeddings = self.embeddings.embed_documents(texts)
                return embeddings
            
            else:
                raise ValueError(f"Unsupported provider: {self.provider}")
                
        except Exception as e:
            logger.error(f"Error generating embeddings: {str(e)}")
            raise
    
    def get_embedding_dimension(self) -> int:
        """
        Get the dimension of the embedding vectors.
        
        Returns:
            Embedding dimension
        """
        try:
            if self.provider == "sentence_transformers":
                return self.model.get_sentence_embedding_dimension()
            
            elif self.provider in ["openai", "huggingface"]:
                # Generate a test embedding to get dimension
                test_embedding = self.generate_embedding("test")
                return len(test_embedding)
            
            else:
                raise ValueError(f"Unsupported provider: {self.provider}")
                
        except Exception as e:
            logger.error(f"Error getting embedding dimension: {str(e)}")
            raise
    
    def compute_similarity(self, embedding1: List[float], embedding2: List[float]) -> float:
        """
        Compute cosine similarity between two embeddings.
        
        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector
            
        Returns:
            Cosine similarity score (-1 to 1)
        """
        try:
            # Convert to numpy arrays
            vec1 = np.array(embedding1)
            vec2 = np.array(embedding2)
            
            # Compute cosine similarity
            dot_product = np.dot(vec1, vec2)
            norm1 = np.linalg.norm(vec1)
            norm2 = np.linalg.norm(vec2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            similarity = dot_product / (norm1 * norm2)
            return float(similarity)
            
        except Exception as e:
            logger.error(f"Error computing similarity: {str(e)}")
            raise
    
    def find_most_similar(self, query_embedding: List[float], 
                         candidate_embeddings: List[List[float]], 
                         top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Find most similar embeddings to a query embedding.
        
        Args:
            query_embedding: Query embedding vector
            candidate_embeddings: List of candidate embedding vectors
            top_k: Number of top similar embeddings to return
            
        Returns:
            List of dictionaries with similarity scores and indices
        """
        try:
            similarities = []
            
            for i, candidate_embedding in enumerate(candidate_embeddings):
                similarity = self.compute_similarity(query_embedding, candidate_embedding)
                similarities.append({
                    'index': i,
                    'similarity': similarity
                })
            
            # Sort by similarity (descending)
            similarities.sort(key=lambda x: x['similarity'], reverse=True)
            
            return similarities[:top_k]
            
        except Exception as e:
            logger.error(f"Error finding most similar embeddings: {str(e)}")
            raise
    
    def batch_generate_embeddings(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """
        Generate embeddings in batches for memory efficiency.
        
        Args:
            texts: List of input texts
            batch_size: Size of each batch
            
        Returns:
            List of embedding vectors
        """
        try:
            all_embeddings = []
            
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i + batch_size]
                batch_embeddings = self.generate_embeddings(batch_texts)
                all_embeddings.extend(batch_embeddings)
                
                logger.info(f"Processed batch {i//batch_size + 1}/{(len(texts)-1)//batch_size + 1}")
            
            return all_embeddings
            
        except Exception as e:
            logger.error(f"Error in batch embedding generation: {str(e)}")
            raise
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the current embedding model.
        
        Returns:
            Dictionary with model information
        """
        try:
            info = {
                'provider': self.provider,
                'model_name': self.model_name,
                'embedding_dimension': self.get_embedding_dimension()
            }
            
            if self.provider == "sentence_transformers" and self.model:
                info['max_seq_length'] = getattr(self.model, 'max_seq_length', 'Unknown')
                info['device'] = str(self.model.device) if hasattr(self.model, 'device') else 'Unknown'
            
            return info
            
        except Exception as e:
            logger.error(f"Error getting model info: {str(e)}")
            return {'error': str(e)}
