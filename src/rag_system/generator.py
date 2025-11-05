"""
Response generator for creating answers based on retrieved documents.
Uses LLMs to generate contextual responses.
"""

import logging
from typing import List, Dict, Any, Optional
import openai
from langchain.llms import OpenAI
from langchain.chat_models import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.schema import HumanMessage, SystemMessage

from .retriever import RetrievalResult

logger = logging.getLogger(__name__)


class ResponseGenerator:
    """Generates responses using LLMs based on retrieved documents."""
    
    def __init__(self, 
                 model_name: str = "gpt-3.5-turbo",
                 temperature: float = 0.1,
                 max_tokens: int = 1000):
        """
        Initialize response generator.
        
        Args:
            model_name: Name of the LLM model to use
            temperature: Temperature for response generation
            max_tokens: Maximum tokens in response
        """
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        # Initialize LLM
        self.llm = ChatOpenAI(
            model_name=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            openai_api_key=openai.api_key
        )
        
        # Define system prompt
        self.system_prompt = """You are an AI assistant for ChemCorp Industries, a chemical manufacturing company. 
        Your role is to help employees with onboarding questions by providing accurate, helpful, and contextually relevant information.
        
        Guidelines:
        1. Always base your answers on the provided context documents
        2. If information is not available in the context, clearly state this
        3. Provide specific, actionable information when possible
        4. Include relevant contact information or procedures when mentioned
        5. Maintain a professional and helpful tone
        6. If asked about safety procedures, emphasize the importance of following them
        7. When discussing policies, refer to the specific department or document when possible
        
        Remember: You are helping new employees understand company policies, procedures, and culture."""
        
        logger.info(f"Response generator initialized with model: {model_name}")
    
    def generate_response(self, query: str, 
                        retrieved_docs: List[RetrievalResult],
                        include_sources: bool = True) -> Dict[str, Any]:
        """
        Generate a response based on query and retrieved documents.
        
        Args:
            query: User's question
            retrieved_docs: List of retrieved documents
            include_sources: Whether to include source information
            
        Returns:
            Dictionary with response and metadata
        """
        try:
            if not retrieved_docs:
                return self._generate_no_context_response(query)
            
            # Prepare context from retrieved documents
            context = self._prepare_context(retrieved_docs)
            
            # Create prompt
            prompt = self._create_prompt(query, context, include_sources)
            
            # Generate response
            messages = [
                SystemMessage(content=self.system_prompt),
                HumanMessage(content=prompt)
            ]
            
            response = self.llm(messages)
            response_text = response.content
            
            # Extract sources if requested
            sources = []
            if include_sources:
                sources = self._extract_sources(retrieved_docs)
            
            # Calculate response quality metrics
            quality_metrics = self._calculate_quality_metrics(query, response_text, retrieved_docs)
            
            return {
                'response': response_text,
                'sources': sources,
                'quality_metrics': quality_metrics,
                'model_used': self.model_name,
                'context_chunks': len(retrieved_docs)
            }
            
        except Exception as e:
            logger.error(f"Error generating response: {str(e)}")
            return {
                'response': f"I apologize, but I encountered an error while generating a response: {str(e)}",
                'sources': [],
                'quality_metrics': {'error': True},
                'model_used': self.model_name,
                'context_chunks': 0
            }
    
    def _prepare_context(self, retrieved_docs: List[RetrievalResult]) -> str:
        """Prepare context string from retrieved documents."""
        context_parts = []
        
        for i, doc in enumerate(retrieved_docs, 1):
            # Add document header with metadata
            header = f"Document {i} (Department: {doc.department}, File: {doc.source_file.split('/')[-1]})"
            context_parts.append(f"{header}\n{doc.content}\n")
        
        return "\n".join(context_parts)
    
    def _create_prompt(self, query: str, context: str, include_sources: bool) -> str:
        """Create the prompt for the LLM."""
        prompt_template = """Based on the following context documents from ChemCorp Industries, please answer the user's question.

Context Documents:
{context}

User Question: {query}

Please provide a comprehensive and helpful answer based on the context provided. If the information is not available in the context, please state this clearly.

Answer:"""

        if include_sources:
            prompt_template += "\n\nPlease also mention which documents or departments contain the most relevant information."

        return prompt_template.format(context=context, query=query)
    
    def _extract_sources(self, retrieved_docs: List[RetrievalResult]) -> List[Dict[str, Any]]:
        """Extract source information from retrieved documents."""
        sources = []
        
        for doc in retrieved_docs:
            source = {
                'department': doc.department,
                'file_name': doc.source_file.split('/')[-1],
                'similarity_score': doc.similarity_score,
                'chunk_id': doc.chunk_id
            }
            
            # Add metadata if available
            if doc.metadata:
                if 'headers' in doc.metadata:
                    source['section'] = doc.metadata['headers'][0] if doc.metadata['headers'] else None
                
                if 'emails' in doc.metadata:
                    source['contact_emails'] = doc.metadata['emails']
                
                if 'phones' in doc.metadata:
                    source['contact_phones'] = doc.metadata['phones']
            
            sources.append(source)
        
        return sources
    
    def _calculate_quality_metrics(self, query: str, response: str, 
                                 retrieved_docs: List[RetrievalResult]) -> Dict[str, Any]:
        """Calculate quality metrics for the response."""
        try:
            # Basic metrics
            response_length = len(response.split())
            avg_similarity = sum(doc.similarity_score for doc in retrieved_docs) / len(retrieved_docs)
            
            # Check if response mentions specific departments
            departments = set(doc.department for doc in retrieved_docs)
            dept_mentions = sum(1 for dept in departments if dept.lower() in response.lower())
            
            # Check for contact information in response
            has_contact_info = any(
                key in response.lower() 
                for key in ['email', 'phone', 'contact', 'ext.', 'extension']
            )
            
            # Check for policy/procedure mentions
            has_policy_info = any(
                key in response.lower() 
                for key in ['policy', 'procedure', 'guideline', 'requirement', 'standard']
            )
            
            return {
                'response_length': response_length,
                'average_similarity': round(avg_similarity, 3),
                'departments_referenced': dept_mentions,
                'has_contact_info': has_contact_info,
                'has_policy_info': has_policy_info,
                'context_utilization': min(1.0, response_length / 50)  # Rough measure
            }
            
        except Exception as e:
            logger.error(f"Error calculating quality metrics: {str(e)}")
            return {'error': str(e)}
    
    def _generate_no_context_response(self, query: str) -> Dict[str, Any]:
        """Generate response when no context is available."""
        no_context_prompt = f"""I don't have specific information about "{query}" in our company knowledge base. 
        
        For the most accurate and up-to-date information, I recommend:
        1. Contacting the relevant department directly
        2. Checking the company intranet or employee portal
        3. Speaking with your supervisor or HR representative
        4. Consulting the employee handbook
        
        If you have a specific question about company policies, procedures, or benefits, please try rephrasing your question or contact HR at hr@chemcorp.com or ext. 2000."""
        
        return {
            'response': no_context_prompt,
            'sources': [],
            'quality_metrics': {'no_context': True},
            'model_used': self.model_name,
            'context_chunks': 0
        }
    
    def generate_follow_up_questions(self, query: str, 
                                   retrieved_docs: List[RetrievalResult]) -> List[str]:
        """
        Generate follow-up questions based on the query and retrieved documents.
        
        Args:
            query: Original query
            retrieved_docs: Retrieved documents
            
        Returns:
            List of suggested follow-up questions
        """
        try:
            if not retrieved_docs:
                return []
            
            # Extract topics from retrieved documents
            topics = set()
            for doc in retrieved_docs:
                if 'headers' in doc.metadata:
                    topics.update(doc.metadata['headers'])
            
            # Generate follow-up questions based on topics
            follow_ups = []
            
            # Common follow-up patterns
            if any('safety' in doc.department.lower() for doc in retrieved_docs):
                follow_ups.append("What are the specific safety procedures I need to follow?")
                follow_ups.append("Who should I contact for safety-related questions?")
            
            if any('hr' in doc.department.lower() for doc in retrieved_docs):
                follow_ups.append("What are the benefits available to me?")
                follow_ups.append("How do I access my employee portal?")
            
            if any('process' in doc.department.lower() for doc in retrieved_docs):
                follow_ups.append("What training do I need for this process?")
                follow_ups.append("Are there any safety considerations I should know?")
            
            if any('software' in doc.department.lower() for doc in retrieved_docs):
                follow_ups.append("How do I get access to this software?")
                follow_ups.append("Is there training available for this system?")
            
            return follow_ups[:3]  # Return top 3 follow-up questions
            
        except Exception as e:
            logger.error(f"Error generating follow-up questions: {str(e)}")
            return []
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the current model."""
        return {
            'model_name': self.model_name,
            'temperature': self.temperature,
            'max_tokens': self.max_tokens,
            'provider': 'OpenAI'
        }
