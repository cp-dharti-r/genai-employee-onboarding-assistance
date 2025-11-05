"""
Vector store manager that orchestrates document processing and vector storage.
"""

import logging
from typing import List, Dict, Any, Optional
from pathlib import Path

from ..document_processor import DocumentProcessor, Chunk
from .embedding_generator import EmbeddingGenerator
from .vector_database import VectorDatabase

logger = logging.getLogger(__name__)


class VectorStoreManager:
    """Manages the complete vector store pipeline from documents to searchable vectors."""
    
    def __init__(self, 
                 persist_directory: str = "./chroma_db",
                 collection_name: str = "employee_onboarding",
                 embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
                 embedding_provider: str = "sentence_transformers",
                 chunk_size: int = 1000,
                 chunk_overlap: int = 200):
        """
        Initialize vector store manager.
        
        Args:
            persist_directory: Directory to persist the vector database
            collection_name: Name of the collection
            embedding_model: Name of the embedding model
            embedding_provider: Provider for embeddings
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
        """
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        
        # Initialize components
        self.document_processor = DocumentProcessor(chunk_size, chunk_overlap)
        self.embedding_generator = EmbeddingGenerator(embedding_model, embedding_provider)
        self.vector_database = VectorDatabase(persist_directory, collection_name)
        
        logger.info("Vector store manager initialized")
    
    def build_knowledge_base(self, data_directory: str, 
                           departments: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Build the complete knowledge base from documents.
        
        Args:
            data_directory: Directory containing documents
            departments: Optional list of departments to process
            
        Returns:
            Dictionary with build statistics
        """
        try:
            logger.info(f"Building knowledge base from {data_directory}")
            
            # Process documents
            if departments:
                all_chunks = []
                for dept in departments:
                    dept_path = Path(data_directory) / dept.lower()
                    if dept_path.exists():
                        chunks = self.document_processor.process_directory(str(dept_path))
                        all_chunks.extend(chunks)
                        logger.info(f"Processed {dept}: {len(chunks)} chunks")
            else:
                all_chunks = self.document_processor.process_directory(data_directory)
            
            if not all_chunks:
                logger.warning("No chunks generated from documents")
                return {'error': 'No documents processed'}
            
            # Generate embeddings
            logger.info("Generating embeddings...")
            texts = [chunk.content for chunk in all_chunks]
            embeddings = self.embedding_generator.batch_generate_embeddings(texts)
            
            # Store in vector database
            logger.info("Storing in vector database...")
            success = self.vector_database.add_chunks(all_chunks, embeddings)
            
            if not success:
                logger.error("Failed to store chunks in vector database")
                return {'error': 'Failed to store in database'}
            
            # Get statistics
            stats = self.vector_database.get_collection_stats()
            chunk_stats = self.document_processor.get_chunk_statistics(all_chunks)
            
            result = {
                'success': True,
                'total_chunks': len(all_chunks),
                'total_embeddings': len(embeddings),
                'collection_stats': stats,
                'chunk_stats': chunk_stats
            }
            
            logger.info(f"Knowledge base built successfully: {len(all_chunks)} chunks")
            return result
            
        except Exception as e:
            logger.error(f"Error building knowledge base: {str(e)}")
            return {'error': str(e)}
    
    def add_documents(self, file_paths: List[str]) -> Dict[str, Any]:
        """
        Add new documents to the knowledge base.
        
        Args:
            file_paths: List of file paths to add
            
        Returns:
            Dictionary with add statistics
        """
        try:
            all_chunks = []
            
            for file_path in file_paths:
                chunks = self.document_processor.process_document(file_path)
                all_chunks.extend(chunks)
                logger.info(f"Processed {file_path}: {len(chunks)} chunks")
            
            if not all_chunks:
                return {'error': 'No chunks generated'}
            
            # Generate embeddings
            texts = [chunk.content for chunk in all_chunks]
            embeddings = self.embedding_generator.batch_generate_embeddings(texts)
            
            # Store in vector database
            success = self.vector_database.add_chunks(all_chunks, embeddings)
            
            if not success:
                return {'error': 'Failed to store in database'}
            
            return {
                'success': True,
                'chunks_added': len(all_chunks),
                'files_processed': len(file_paths)
            }
            
        except Exception as e:
            logger.error(f"Error adding documents: {str(e)}")
            return {'error': str(e)}
    
    def search(self, query: str, 
               top_k: int = 5, 
               department: Optional[str] = None,
               file_name: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Search the knowledge base.
        
        Args:
            query: Search query
            top_k: Number of results to return
            department: Optional department filter
            file_name: Optional file name filter
            
        Returns:
            List of search results
        """
        try:
            # Build filter dictionary
            filter_dict = {}
            if department:
                filter_dict['department'] = department
            if file_name:
                filter_dict['source_file'] = {"$contains": file_name}
            
            # Search using text query
            results = self.vector_database.search_by_text(
                query, 
                self.embedding_generator, 
                top_k, 
                filter_dict
            )
            
            # Add similarity scores (convert distance to similarity)
            for result in results:
                if result.get('distance') is not None:
                    # Convert distance to similarity (assuming cosine distance)
                    distance = result['distance']
                    similarity = 1 - distance  # For cosine distance
                    result['similarity'] = max(0, min(1, similarity))
                else:
                    result['similarity'] = 1.0  # Default similarity
            
            logger.info(f"Search completed: {len(results)} results for '{query}'")
            return results
            
        except Exception as e:
            logger.error(f"Error searching knowledge base: {str(e)}")
            return []
    
    def get_department_chunks(self, department: str, limit: int = 100) -> List[Dict[str, Any]]:
        """
        Get chunks from a specific department.
        
        Args:
            department: Department name
            limit: Maximum number of chunks to return
            
        Returns:
            List of chunk data
        """
        try:
            return self.vector_database.get_chunks_by_department(department, limit)
        except Exception as e:
            logger.error(f"Error getting department chunks: {str(e)}")
            return []
    
    def get_file_chunks(self, file_name: str, limit: int = 100) -> List[Dict[str, Any]]:
        """
        Get chunks from a specific file.
        
        Args:
            file_name: File name
            limit: Maximum number of chunks to return
            
        Returns:
            List of chunk data
        """
        try:
            return self.vector_database.get_chunks_by_file(file_name, limit)
        except Exception as e:
            logger.error(f"Error getting file chunks: {str(e)}")
            return []
    
    def get_knowledge_base_stats(self) -> Dict[str, Any]:
        """
        Get comprehensive statistics about the knowledge base.
        
        Returns:
            Dictionary with statistics
        """
        try:
            collection_stats = self.vector_database.get_collection_stats()
            model_info = self.embedding_generator.get_model_info()
            
            return {
                'collection_stats': collection_stats,
                'model_info': model_info,
                'persist_directory': self.persist_directory,
                'collection_name': self.collection_name
            }
            
        except Exception as e:
            logger.error(f"Error getting knowledge base stats: {str(e)}")
            return {'error': str(e)}
    
    def reset_knowledge_base(self) -> bool:
        """
        Reset the knowledge base (delete all data).
        
        Returns:
            True if successful, False otherwise
        """
        try:
            success = self.vector_database.reset_collection()
            if success:
                logger.info("Knowledge base reset successfully")
            return success
        except Exception as e:
            logger.error(f"Error resetting knowledge base: {str(e)}")
            return False
    
    def update_chunk(self, chunk_id: str, new_content: str) -> bool:
        """
        Update a specific chunk.
        
        Args:
            chunk_id: ID of the chunk to update
            new_content: New content for the chunk
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Get existing chunk
            existing_chunk = self.vector_database.get_chunk_by_id(chunk_id)
            if not existing_chunk:
                logger.error(f"Chunk not found: {chunk_id}")
                return False
            
            # Generate new embedding
            new_embedding = self.embedding_generator.generate_embedding(new_content)
            
            # Update chunk
            success = self.vector_database.update_chunk(
                chunk_id, 
                new_content, 
                new_embedding, 
                existing_chunk['metadata']
            )
            
            if success:
                logger.info(f"Updated chunk: {chunk_id}")
            
            return success
            
        except Exception as e:
            logger.error(f"Error updating chunk: {str(e)}")
            return False
    
    def delete_chunk(self, chunk_id: str) -> bool:
        """
        Delete a specific chunk.
        
        Args:
            chunk_id: ID of the chunk to delete
            
        Returns:
            True if successful, False otherwise
        """
        try:
            success = self.vector_database.delete_chunk(chunk_id)
            if success:
                logger.info(f"Deleted chunk: {chunk_id}")
            return success
        except Exception as e:
            logger.error(f"Error deleting chunk: {str(e)}")
            return False
    
    def close(self):
        """Close all connections."""
        try:
            self.vector_database.close()
            logger.info("Vector store manager closed")
        except Exception as e:
            logger.error(f"Error closing vector store manager: {str(e)}")
