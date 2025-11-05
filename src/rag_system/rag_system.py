"""
Main RAG system that combines retrieval and generation.
Orchestrates the complete question-answering pipeline.
"""

import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

from .retriever import DocumentRetriever, RetrievalResult
from .generator import ResponseGenerator

logger = logging.getLogger(__name__)


@dataclass
class RAGResponse:
    """Represents a complete RAG response."""
    answer: str
    sources: List[Dict[str, Any]]
    retrieval_results: List[RetrievalResult]
    quality_metrics: Dict[str, Any]
    follow_up_questions: List[str]
    model_info: Dict[str, Any]


class RAGSystem:
    """Main RAG system that combines retrieval and generation."""
    
    def __init__(self, 
                 vector_store_manager,
                 similarity_threshold: float = 0.7,
                 model_name: str = "gpt-3.5-turbo",
                 temperature: float = 0.1,
                 max_tokens: int = 1000):
        """
        Initialize RAG system.
        
        Args:
            vector_store_manager: VectorStoreManager instance
            similarity_threshold: Minimum similarity for retrieval
            model_name: LLM model name
            temperature: LLM temperature
            max_tokens: Maximum tokens for response
        """
        self.vector_store_manager = vector_store_manager
        
        # Initialize components
        self.retriever = DocumentRetriever(vector_store_manager, similarity_threshold)
        self.generator = ResponseGenerator(model_name, temperature, max_tokens)
        
        logger.info("RAG system initialized")
    
    def ask(self, question: str, 
           top_k: int = 5,
           department: Optional[str] = None,
           file_name: Optional[str] = None,
           include_sources: bool = True,
           generate_follow_ups: bool = True) -> RAGResponse:
        """
        Ask a question and get a complete RAG response.
        
        Args:
            question: User's question
            top_k: Number of documents to retrieve
            department: Optional department filter
            file_name: Optional file name filter
            include_sources: Whether to include source information
            generate_follow_ups: Whether to generate follow-up questions
            
        Returns:
            Complete RAGResponse object
        """
        try:
            logger.info(f"Processing question: {question}")
            
            # Step 1: Retrieve relevant documents
            retrieval_results = self.retriever.retrieve(
                query=question,
                top_k=top_k,
                department=department,
                file_name=file_name
            )
            
            logger.info(f"Retrieved {len(retrieval_results)} documents")
            
            # Step 2: Generate response
            generation_result = self.generator.generate_response(
                query=question,
                retrieved_docs=retrieval_results,
                include_sources=include_sources
            )
            
            # Step 3: Generate follow-up questions if requested
            follow_up_questions = []
            if generate_follow_ups:
                follow_up_questions = self.generator.generate_follow_up_questions(
                    question, retrieval_results
                )
            
            # Step 4: Create complete response
            response = RAGResponse(
                answer=generation_result['response'],
                sources=generation_result.get('sources', []),
                retrieval_results=retrieval_results,
                quality_metrics=generation_result.get('quality_metrics', {}),
                follow_up_questions=follow_up_questions,
                model_info=self.generator.get_model_info()
            )
            
            logger.info("RAG response generated successfully")
            return response
            
        except Exception as e:
            logger.error(f"Error in RAG system: {str(e)}")
            # Return error response
            return RAGResponse(
                answer=f"I apologize, but I encountered an error while processing your question: {str(e)}",
                sources=[],
                retrieval_results=[],
                quality_metrics={'error': True},
                follow_up_questions=[],
                model_info=self.generator.get_model_info()
            )
    
    def ask_with_keywords(self, question: str, 
                         keywords: List[str],
                         top_k: int = 5,
                         department: Optional[str] = None) -> RAGResponse:
        """
        Ask a question using keyword-based retrieval.
        
        Args:
            question: User's question
            keywords: Additional keywords for retrieval
            top_k: Number of documents to retrieve
            department: Optional department filter
            
        Returns:
            Complete RAGResponse object
        """
        try:
            # Use keyword-based retrieval
            retrieval_results = self.retriever.retrieve_by_keywords(
                keywords=keywords,
                top_k=top_k,
                department=department
            )
            
            # Generate response
            generation_result = self.generator.generate_response(
                query=question,
                retrieved_docs=retrieval_results,
                include_sources=True
            )
            
            # Generate follow-up questions
            follow_up_questions = self.generator.generate_follow_up_questions(
                question, retrieval_results
            )
            
            return RAGResponse(
                answer=generation_result['response'],
                sources=generation_result.get('sources', []),
                retrieval_results=retrieval_results,
                quality_metrics=generation_result.get('quality_metrics', {}),
                follow_up_questions=follow_up_questions,
                model_info=self.generator.get_model_info()
            )
            
        except Exception as e:
            logger.error(f"Error in keyword-based RAG: {str(e)}")
            return RAGResponse(
                answer=f"Error processing keyword-based question: {str(e)}",
                sources=[],
                retrieval_results=[],
                quality_metrics={'error': True},
                follow_up_questions=[],
                model_info=self.generator.get_model_info()
            )
    
    def get_department_info(self, department: str, 
                          question: str = "What information is available?") -> RAGResponse:
        """
        Get information about a specific department.
        
        Args:
            department: Department name
            question: Specific question about the department
            
        Returns:
            RAGResponse focused on the department
        """
        return self.ask(
            question=question,
            department=department,
            top_k=10,
            include_sources=True
        )
    
    def search_by_topic(self, topic: str, 
                       department: Optional[str] = None) -> RAGResponse:
        """
        Search for information about a specific topic.
        
        Args:
            topic: Topic to search for
            department: Optional department filter
            
        Returns:
            RAGResponse about the topic
        """
        return self.ask(
            question=f"Tell me about {topic}",
            department=department,
            top_k=8,
            include_sources=True
        )
    
    def get_system_stats(self) -> Dict[str, Any]:
        """
        Get comprehensive system statistics.
        
        Returns:
            Dictionary with system statistics
        """
        try:
            # Get vector store stats
            vector_stats = self.vector_store_manager.get_knowledge_base_stats()
            
            # Get retrieval stats for a sample query
            sample_query = "employee benefits"
            retrieval_stats = self.retriever.get_retrieval_stats(sample_query)
            
            # Get model info
            model_info = self.generator.get_model_info()
            
            return {
                'vector_store_stats': vector_stats,
                'retrieval_stats': retrieval_stats,
                'model_info': model_info,
                'similarity_threshold': self.retriever.similarity_threshold
            }
            
        except Exception as e:
            logger.error(f"Error getting system stats: {str(e)}")
            return {'error': str(e)}
    
    def evaluate_response_quality(self, response: RAGResponse) -> Dict[str, Any]:
        """
        Evaluate the quality of a RAG response.
        
        Args:
            response: RAGResponse to evaluate
            
        Returns:
            Dictionary with quality evaluation metrics
        """
        try:
            metrics = response.quality_metrics.copy()
            
            # Add additional quality checks
            answer_length = len(response.answer.split())
            has_sources = len(response.sources) > 0
            has_follow_ups = len(response.follow_up_questions) > 0
            
            # Check for specific quality indicators
            has_contact_info = any(
                key in response.answer.lower() 
                for key in ['email', 'phone', 'contact', 'ext.', 'extension']
            )
            
            has_department_info = any(
                dept in response.answer.lower() 
                for dept in ['hr', 'safety', 'process', 'software', 'security', 'quality']
            )
            
            # Calculate overall quality score
            quality_score = 0
            if answer_length > 20: quality_score += 0.2
            if has_sources: quality_score += 0.2
            if has_follow_ups: quality_score += 0.1
            if has_contact_info: quality_score += 0.2
            if has_department_info: quality_score += 0.2
            if metrics.get('average_similarity', 0) > 0.7: quality_score += 0.1
            
            metrics.update({
                'answer_length': answer_length,
                'has_sources': has_sources,
                'has_follow_ups': has_follow_ups,
                'has_contact_info': has_contact_info,
                'has_department_info': has_department_info,
                'overall_quality_score': min(1.0, quality_score)
            })
            
            return metrics
            
        except Exception as e:
            logger.error(f"Error evaluating response quality: {str(e)}")
            return {'error': str(e)}
    
    def batch_ask(self, questions: List[str], 
                 top_k: int = 5) -> List[RAGResponse]:
        """
        Process multiple questions in batch.
        
        Args:
            questions: List of questions
            top_k: Number of documents to retrieve per question
            
        Returns:
            List of RAGResponse objects
        """
        responses = []
        
        for question in questions:
            try:
                response = self.ask(question, top_k=top_k)
                responses.append(response)
            except Exception as e:
                logger.error(f"Error processing question '{question}': {str(e)}")
                # Add error response
                responses.append(RAGResponse(
                    answer=f"Error processing question: {str(e)}",
                    sources=[],
                    retrieval_results=[],
                    quality_metrics={'error': True},
                    follow_up_questions=[],
                    model_info=self.generator.get_model_info()
                ))
        
        return responses
