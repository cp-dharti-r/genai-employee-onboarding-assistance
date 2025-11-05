"""
Vector database implementation using ChromaDB.
Handles storage, retrieval, and management of vector embeddings.
"""

import logging
from typing import List, Dict, Any, Optional, Tuple
import uuid
from pathlib import Path

import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions

from ..document_processor.text_splitter import Chunk

logger = logging.getLogger(__name__)


class VectorDatabase:
    """Vector database using ChromaDB for storing and retrieving embeddings."""
    
    def __init__(self, persist_directory: str = "./chroma_db", 
                 collection_name: str = "employee_onboarding"):
        """
        Initialize vector database.
        
        Args:
            persist_directory: Directory to persist the database
            collection_name: Name of the collection to use
        """
        self.persist_directory = Path(persist_directory)
        self.collection_name = collection_name
        self.client = None
        self.collection = None
        
        self._initialize_database()
    
    def _initialize_database(self):
        """Initialize ChromaDB client and collection."""
        try:
            # Create persist directory if it doesn't exist
            self.persist_directory.mkdir(parents=True, exist_ok=True)
            
            # Initialize ChromaDB client
            self.client = chromadb.PersistentClient(
                path=str(self.persist_directory),
                settings=Settings(
                    anonymized_telemetry=False,
                    allow_reset=True
                )
            )
            
            # Get or create collection
            try:
                self.collection = self.client.get_collection(
                    name=self.collection_name
                )
                logger.info(f"Loaded existing collection: {self.collection_name}")
            except Exception:
                # Collection doesn't exist, create it
                self.collection = self.client.create_collection(
                    name=self.collection_name,
                    metadata={"description": "Employee onboarding knowledge base"}
                )
                logger.info(f"Created new collection: {self.collection_name}")
            
        except Exception as e:
            logger.error(f"Error initializing vector database: {str(e)}")
            raise
    
    def add_chunks(self, chunks: List[Chunk], embeddings: List[List[float]]) -> bool:
        """
        Add chunks and their embeddings to the database.
        
        Args:
            chunks: List of Chunk objects
            embeddings: List of embedding vectors
            
        Returns:
            True if successful, False otherwise
        """
        try:
            if len(chunks) != len(embeddings):
                raise ValueError("Number of chunks must match number of embeddings")
            
            # Prepare data for ChromaDB
            ids = [chunk.chunk_id for chunk in chunks]
            documents = [chunk.content for chunk in chunks]
            metadatas = []
            
            for chunk in chunks:
                metadata = {
                    'source_file': chunk.source_file,
                    'department': chunk.department,
                    'chunk_index': chunk.chunk_index,
                    'start_char': chunk.start_char,
                    'end_char': chunk.end_char
                }
                
                # Add chunk metadata if available
                if chunk.metadata:
                    metadata.update(chunk.metadata)
                
                metadatas.append(metadata)
            
            # Add to collection
            self.collection.add(
                ids=ids,
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas
            )
            
            logger.info(f"Added {len(chunks)} chunks to vector database")
            return True
            
        except Exception as e:
            logger.error(f"Error adding chunks to database: {str(e)}")
            return False
    
    def search(self, query_embedding: List[float], 
               top_k: int = 5, 
               filter_dict: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Search for similar chunks using vector similarity.
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of top results to return
            filter_dict: Optional metadata filters
            
        Returns:
            List of search results with metadata
        """
        try:
            # Perform vector search
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=filter_dict
            )
            
            # Format results
            search_results = []
            
            if results['ids'] and results['ids'][0]:
                for i in range(len(results['ids'][0])):
                    result = {
                        'id': results['ids'][0][i],
                        'document': results['documents'][0][i],
                        'metadata': results['metadatas'][0][i],
                        'distance': results['distances'][0][i] if 'distances' in results else None
                    }
                    search_results.append(result)
            
            logger.info(f"Found {len(search_results)} results for query")
            return search_results
            
        except Exception as e:
            logger.error(f"Error searching vector database: {str(e)}")
            return []
    
    def search_by_text(self, query_text: str, 
                      embedding_generator, 
                      top_k: int = 5,
                      filter_dict: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Search using text query (converts to embedding first).
        
        Args:
            query_text: Text query
            embedding_generator: EmbeddingGenerator instance
            top_k: Number of top results to return
            filter_dict: Optional metadata filters
            
        Returns:
            List of search results with metadata
        """
        try:
            # Generate embedding for query text
            query_embedding = embedding_generator.generate_embedding(query_text)
            
            # Perform vector search
            return self.search(query_embedding, top_k, filter_dict)
            
        except Exception as e:
            logger.error(f"Error searching by text: {str(e)}")
            return []
    
    def get_chunk_by_id(self, chunk_id: str) -> Optional[Dict[str, Any]]:
        """
        Get a specific chunk by its ID.
        
        Args:
            chunk_id: ID of the chunk to retrieve
            
        Returns:
            Chunk data if found, None otherwise
        """
        try:
            results = self.collection.get(ids=[chunk_id])
            
            if results['ids'] and len(results['ids']) > 0:
                return {
                    'id': results['ids'][0],
                    'document': results['documents'][0],
                    'metadata': results['metadatas'][0],
                    'embedding': results['embeddings'][0] if 'embeddings' in results else None
                }
            
            return None
            
        except Exception as e:
            logger.error(f"Error getting chunk by ID: {str(e)}")
            return None
    
    def get_chunks_by_department(self, department: str, limit: int = 100) -> List[Dict[str, Any]]:
        """
        Get chunks filtered by department.
        
        Args:
            department: Department to filter by
            limit: Maximum number of chunks to return
            
        Returns:
            List of chunk data
        """
        try:
            results = self.collection.get(
                where={"department": department},
                limit=limit
            )
            
            chunks = []
            if results['ids']:
                for i in range(len(results['ids'])):
                    chunk = {
                        'id': results['ids'][i],
                        'document': results['documents'][i],
                        'metadata': results['metadatas'][i],
                        'embedding': results['embeddings'][i] if 'embeddings' in results else None
                    }
                    chunks.append(chunk)
            
            return chunks
            
        except Exception as e:
            logger.error(f"Error getting chunks by department: {str(e)}")
            return []
    
    def get_chunks_by_file(self, file_name: str, limit: int = 100) -> List[Dict[str, Any]]:
        """
        Get chunks filtered by source file.
        
        Args:
            file_name: File name to filter by
            limit: Maximum number of chunks to return
            
        Returns:
            List of chunk data
        """
        try:
            results = self.collection.get(
                where={"source_file": {"$contains": file_name}},
                limit=limit
            )
            
            chunks = []
            if results['ids']:
                for i in range(len(results['ids'])):
                    chunk = {
                        'id': results['ids'][i],
                        'document': results['documents'][i],
                        'metadata': results['metadatas'][i],
                        'embedding': results['embeddings'][i] if 'embeddings' in results else None
                    }
                    chunks.append(chunk)
            
            return chunks
            
        except Exception as e:
            logger.error(f"Error getting chunks by file: {str(e)}")
            return []
    
    def update_chunk(self, chunk_id: str, content: str, 
                    embedding: List[float], metadata: Dict[str, Any]) -> bool:
        """
        Update an existing chunk.
        
        Args:
            chunk_id: ID of the chunk to update
            content: New content
            embedding: New embedding vector
            metadata: New metadata
            
        Returns:
            True if successful, False otherwise
        """
        try:
            self.collection.update(
                ids=[chunk_id],
                documents=[content],
                embeddings=[embedding],
                metadatas=[metadata]
            )
            
            logger.info(f"Updated chunk: {chunk_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error updating chunk: {str(e)}")
            return False
    
    def delete_chunk(self, chunk_id: str) -> bool:
        """
        Delete a chunk by its ID.
        
        Args:
            chunk_id: ID of the chunk to delete
            
        Returns:
            True if successful, False otherwise
        """
        try:
            self.collection.delete(ids=[chunk_id])
            logger.info(f"Deleted chunk: {chunk_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error deleting chunk: {str(e)}")
            return False
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the collection.
        
        Returns:
            Dictionary with collection statistics
        """
        try:
            count = self.collection.count()
            
            # Get sample of metadata to analyze
            sample_results = self.collection.get(limit=1000)
            
            # Analyze departments
            departments = {}
            files = {}
            
            if sample_results['metadatas']:
                for metadata in sample_results['metadatas']:
                    dept = metadata.get('department', 'Unknown')
                    departments[dept] = departments.get(dept, 0) + 1
                    
                    file_name = metadata.get('source_file', 'Unknown')
                    files[file_name] = files.get(file_name, 0) + 1
            
            return {
                'total_chunks': count,
                'departments': departments,
                'files': files,
                'collection_name': self.collection_name
            }
            
        except Exception as e:
            logger.error(f"Error getting collection stats: {str(e)}")
            return {'error': str(e)}
    
    def reset_collection(self) -> bool:
        """
        Reset the collection (delete all data).
        
        Returns:
            True if successful, False otherwise
        """
        try:
            self.client.delete_collection(name=self.collection_name)
            self.collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"description": "Employee onboarding knowledge base"}
            )
            logger.info(f"Reset collection: {self.collection_name}")
            return True
            
        except Exception as e:
            logger.error(f"Error resetting collection: {str(e)}")
            return False
    
    def close(self):
        """Close the database connection."""
        try:
            if self.client:
                # ChromaDB doesn't require explicit closing
                pass
            logger.info("Vector database connection closed")
        except Exception as e:
            logger.error(f"Error closing database: {str(e)}")
