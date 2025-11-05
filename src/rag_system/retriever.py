"""
Document retriever for finding relevant chunks based on queries.
Implements various retrieval strategies and ranking methods.
"""

import logging
from typing import List, Dict, Any, Optional, Tuple
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """Represents a retrieval result with metadata."""
    content: str
    metadata: Dict[str, Any]
    similarity_score: float
    source_file: str
    department: str
    chunk_id: str


class DocumentRetriever:
    """Retrieves relevant documents based on queries using various strategies."""
    
    def __init__(self, vector_store_manager, similarity_threshold: float = 0.7):
        """
        Initialize document retriever.
        
        Args:
            vector_store_manager: VectorStoreManager instance
            similarity_threshold: Minimum similarity score for results
        """
        self.vector_store_manager = vector_store_manager
        self.similarity_threshold = similarity_threshold
    
    def retrieve(self, query: str, 
                top_k: int = 5,
                department: Optional[str] = None,
                file_name: Optional[str] = None,
                use_reranking: bool = True) -> List[RetrievalResult]:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query: Search query
            top_k: Number of results to retrieve
            department: Optional department filter
            file_name: Optional file name filter
            use_reranking: Whether to use reranking for better results
            
        Returns:
            List of RetrievalResult objects
        """
        try:
            # Initial retrieval with more results for reranking
            initial_k = top_k * 3 if use_reranking else top_k
            
            # Search vector database
            search_results = self.vector_store_manager.search(
                query=query,
                top_k=initial_k,
                department=department,
                file_name=file_name
            )
            
            if not search_results:
                logger.warning(f"No results found for query: {query}")
                return []
            
            # Convert to RetrievalResult objects
            results = []
            for result in search_results:
                retrieval_result = RetrievalResult(
                    content=result['document'],
                    metadata=result['metadata'],
                    similarity_score=result.get('similarity', 0.0),
                    source_file=result['metadata'].get('source_file', 'Unknown'),
                    department=result['metadata'].get('department', 'Unknown'),
                    chunk_id=result['id']
                )
                results.append(retrieval_result)
            
            # Filter by similarity threshold
            results = [r for r in results if r.similarity_score >= self.similarity_threshold]
            
            # Rerank if requested
            if use_reranking and len(results) > top_k:
                results = self._rerank_results(query, results)
            
            # Return top_k results
            return results[:top_k]
            
        except Exception as e:
            logger.error(f"Error retrieving documents: {str(e)}")
            return []
    
    def retrieve_by_keywords(self, keywords: List[str], 
                           top_k: int = 5,
                           department: Optional[str] = None) -> List[RetrievalResult]:
        """
        Retrieve documents using keyword matching.
        
        Args:
            keywords: List of keywords to search for
            top_k: Number of results to return
            department: Optional department filter
            
        Returns:
            List of RetrievalResult objects
        """
        try:
            # Create keyword-based query
            query = " ".join(keywords)
            
            # Retrieve using standard method
            results = self.retrieve(query, top_k, department)
            
            # Additional keyword-based filtering
            keyword_results = []
            for result in results:
                content_lower = result.content.lower()
                keyword_matches = sum(1 for keyword in keywords if keyword.lower() in content_lower)
                
                if keyword_matches > 0:
                    # Boost score based on keyword matches
                    result.similarity_score += keyword_matches * 0.1
                    keyword_results.append(result)
            
            # Sort by updated similarity score
            keyword_results.sort(key=lambda x: x.similarity_score, reverse=True)
            
            return keyword_results[:top_k]
            
        except Exception as e:
            logger.error(f"Error retrieving by keywords: {str(e)}")
            return []
    
    def retrieve_by_department(self, query: str, 
                             department: str, 
                             top_k: int = 5) -> List[RetrievalResult]:
        """
        Retrieve documents from a specific department.
        
        Args:
            query: Search query
            department: Department to search in
            top_k: Number of results to return
            
        Returns:
            List of RetrievalResult objects
        """
        return self.retrieve(query, top_k, department=department)
    
    def retrieve_by_file(self, query: str, 
                        file_name: str, 
                        top_k: int = 5) -> List[RetrievalResult]:
        """
        Retrieve documents from a specific file.
        
        Args:
            query: Search query
            file_name: File name to search in
            top_k: Number of results to return
            
        Returns:
            List of RetrievalResult objects
        """
        return self.retrieve(query, top_k, file_name=file_name)
    
    def _rerank_results(self, query: str, results: List[RetrievalResult]) -> List[RetrievalResult]:
        """
        Rerank results using additional scoring factors.
        
        Args:
            query: Original query
            results: List of results to rerank
            
        Returns:
            Reranked list of results
        """
        try:
            query_lower = query.lower()
            query_words = set(query_lower.split())
            
            for result in results:
                # Calculate additional scoring factors
                content_lower = result.content.lower()
                content_words = set(content_lower.split())
                
                # Word overlap score
                word_overlap = len(query_words.intersection(content_words))
                word_overlap_score = word_overlap / len(query_words) if query_words else 0
                
                # Title/header boost
                title_boost = 0
                if 'headers' in result.metadata:
                    for header in result.metadata['headers']:
                        if any(word in header.lower() for word in query_words):
                            title_boost += 0.2
                
                # Department relevance
                dept_relevance = 0.1 if result.department != 'GENERAL' else 0
                
                # Contact information boost
                contact_boost = 0
                if any(key in result.metadata for key in ['emails', 'phones']):
                    contact_boost = 0.1
                
                # Calculate final score
                final_score = (
                    result.similarity_score * 0.6 +  # Vector similarity
                    word_overlap_score * 0.2 +       # Word overlap
                    title_boost +                    # Title relevance
                    dept_relevance +                 # Department relevance
                    contact_boost                    # Contact information
                )
                
                result.similarity_score = min(1.0, final_score)
            
            # Sort by final score
            results.sort(key=lambda x: x.similarity_score, reverse=True)
            
            return results
            
        except Exception as e:
            logger.error(f"Error reranking results: {str(e)}")
            return results
    
    def get_retrieval_stats(self, query: str, 
                          department: Optional[str] = None) -> Dict[str, Any]:
        """
        Get statistics about retrieval performance.
        
        Args:
            query: Search query
            department: Optional department filter
            
        Returns:
            Dictionary with retrieval statistics
        """
        try:
            # Perform retrieval
            results = self.retrieve(query, top_k=10, department=department)
            
            if not results:
                return {'total_results': 0, 'average_similarity': 0}
            
            # Calculate statistics
            similarities = [r.similarity_score for r in results]
            departments = [r.department for r in results]
            files = [r.source_file for r in results]
            
            # Department distribution
            dept_counts = {}
            for dept in departments:
                dept_counts[dept] = dept_counts.get(dept, 0) + 1
            
            # File distribution
            file_counts = {}
            for file in files:
                file_name = file.split('/')[-1] if '/' in file else file
                file_counts[file_name] = file_counts.get(file_name, 0) + 1
            
            return {
                'total_results': len(results),
                'average_similarity': sum(similarities) / len(similarities),
                'max_similarity': max(similarities),
                'min_similarity': min(similarities),
                'department_distribution': dept_counts,
                'file_distribution': file_counts
            }
            
        except Exception as e:
            logger.error(f"Error getting retrieval stats: {str(e)}")
            return {'error': str(e)}
    
    def find_similar_chunks(self, chunk_id: str, top_k: int = 5) -> List[RetrievalResult]:
        """
        Find chunks similar to a specific chunk.
        
        Args:
            chunk_id: ID of the reference chunk
            top_k: Number of similar chunks to return
            
        Returns:
            List of similar RetrievalResult objects
        """
        try:
            # Get the reference chunk
            chunk_data = self.vector_store_manager.vector_database.get_chunk_by_id(chunk_id)
            if not chunk_data:
                logger.warning(f"Chunk not found: {chunk_id}")
                return []
            
            # Use the chunk content as a query
            query = chunk_data['document']
            
            # Retrieve similar chunks (excluding the reference chunk itself)
            results = self.retrieve(query, top_k + 1)
            
            # Filter out the reference chunk
            similar_results = [r for r in results if r.chunk_id != chunk_id]
            
            return similar_results[:top_k]
            
        except Exception as e:
            logger.error(f"Error finding similar chunks: {str(e)}")
            return []
