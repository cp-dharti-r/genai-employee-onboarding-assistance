"""
Tests for RAG system functionality.
"""

import unittest
import tempfile
import os
from pathlib import Path
import sys

# Add src to Python path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rag_system import RAGSystem, DocumentRetriever, ResponseGenerator
from vector_store import VectorStoreManager
from document_processor import DocumentProcessor


class TestRAGSystem(unittest.TestCase):
    """Test RAG system functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        
        # Create test documents
        self.test_data_dir = Path(self.temp_dir) / "test_data"
        self.test_data_dir.mkdir()
        
        # Create HR document
        hr_dir = self.test_data_dir / "hr"
        hr_dir.mkdir()
        hr_file = hr_dir / "test_hr.md"
        hr_file.write_text("""# HR Policies
        
## Vacation Policy
Employees get 15 days of vacation per year.

## Benefits
Health insurance is provided.
        """)
        
        # Create Safety document
        safety_dir = self.test_data_dir / "safety"
        safety_dir.mkdir()
        safety_file = safety_dir / "test_safety.md"
        safety_file.write_text("""# Safety Procedures
        
## PPE Requirements
All employees must wear safety glasses and hard hats.

## Emergency Procedures
In case of emergency, call 911.
        """)
        
        # Initialize vector store manager
        self.vector_store_manager = VectorStoreManager(
            persist_directory=str(Path(self.temp_dir) / "chroma_db"),
            collection_name="test_collection",
            embedding_model="sentence-transformers/all-MiniLM-L6-v2",
            chunk_size=200,
            chunk_overlap=50
        )
        
        # Build knowledge base
        result = self.vector_store_manager.build_knowledge_base(str(self.test_data_dir))
        self.assertTrue(result.get('success', False))
        
        # Initialize RAG system
        self.rag_system = RAGSystem(
            vector_store_manager=self.vector_store_manager,
            similarity_threshold=0.5,
            model_name="gpt-3.5-turbo",
            temperature=0.1,
            max_tokens=500
        )
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir)
    
    def test_ask_question(self):
        """Test asking a question."""
        response = self.rag_system.ask("What are the vacation policies?")
        
        self.assertIsNotNone(response.answer)
        self.assertIsInstance(response.answer, str)
        self.assertGreater(len(response.answer), 0)
        self.assertIsInstance(response.sources, list)
    
    def test_ask_with_department_filter(self):
        """Test asking with department filter."""
        response = self.rag_system.ask(
            "What safety equipment do I need?",
            department="SAFETY"
        )
        
        self.assertIsNotNone(response.answer)
        # Check that sources are from safety department
        if response.sources:
            for source in response.sources:
                self.assertEqual(source['department'], 'SAFETY')
    
    def test_ask_with_keywords(self):
        """Test asking with keyword-based retrieval."""
        response = self.rag_system.ask_with_keywords(
            question="Tell me about vacation",
            keywords=["vacation", "time off", "leave"],
            top_k=3
        )
        
        self.assertIsNotNone(response.answer)
        self.assertIsInstance(response.answer, str)
    
    def test_get_department_info(self):
        """Test getting department-specific information."""
        response = self.rag_system.get_department_info(
            department="HR",
            question="What benefits are available?"
        )
        
        self.assertIsNotNone(response.answer)
        self.assertIsInstance(response.sources, list)
    
    def test_search_by_topic(self):
        """Test searching by topic."""
        response = self.rag_system.search_by_topic("safety equipment")
        
        self.assertIsNotNone(response.answer)
        self.assertIsInstance(response.answer, str)
    
    def test_get_system_stats(self):
        """Test getting system statistics."""
        stats = self.rag_system.get_system_stats()
        
        self.assertIsInstance(stats, dict)
        self.assertIn('vector_store_stats', stats)
        self.assertIn('model_info', stats)
    
    def test_evaluate_response_quality(self):
        """Test response quality evaluation."""
        response = self.rag_system.ask("What are the vacation policies?")
        quality = self.rag_system.evaluate_response_quality(response)
        
        self.assertIsInstance(quality, dict)
        self.assertIn('answer_length', quality)
        self.assertIn('overall_quality_score', quality)
    
    def test_batch_ask(self):
        """Test batch question processing."""
        questions = [
            "What are the vacation policies?",
            "What safety equipment do I need?",
            "What benefits are available?"
        ]
        
        responses = self.rag_system.batch_ask(questions)
        
        self.assertEqual(len(responses), len(questions))
        for response in responses:
            self.assertIsNotNone(response.answer)


class TestDocumentRetriever(unittest.TestCase):
    """Test document retriever functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        
        # Create test vector store
        self.vector_store_manager = VectorStoreManager(
            persist_directory=str(Path(self.temp_dir) / "chroma_db"),
            collection_name="test_collection"
        )
        
        # Create test data
        test_data_dir = Path(self.temp_dir) / "test_data"
        test_data_dir.mkdir()
        
        hr_dir = test_data_dir / "hr"
        hr_dir.mkdir()
        hr_file = hr_dir / "test.txt"
        hr_file.write_text("HR policies and procedures")
        
        # Build knowledge base
        self.vector_store_manager.build_knowledge_base(str(test_data_dir))
        
        # Initialize retriever
        self.retriever = DocumentRetriever(self.vector_store_manager)
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir)
    
    def test_retrieve_documents(self):
        """Test document retrieval."""
        results = self.retriever.retrieve("HR policies", top_k=3)
        
        self.assertIsInstance(results, list)
        for result in results:
            self.assertIsNotNone(result.content)
            self.assertIsNotNone(result.similarity_score)
    
    def test_retrieve_by_department(self):
        """Test department-specific retrieval."""
        results = self.retriever.retrieve_by_department("HR policies", "HR", top_k=3)
        
        self.assertIsInstance(results, list)
        for result in results:
            self.assertEqual(result.department, "HR")
    
    def test_retrieve_by_keywords(self):
        """Test keyword-based retrieval."""
        results = self.retriever.retrieve_by_keywords(
            keywords=["HR", "policies"],
            top_k=3
        )
        
        self.assertIsInstance(results, list)
    
    def test_get_retrieval_stats(self):
        """Test retrieval statistics."""
        stats = self.retriever.get_retrieval_stats("HR policies")
        
        self.assertIsInstance(stats, dict)
        self.assertIn('total_results', stats)
        self.assertIn('average_similarity', stats)


if __name__ == '__main__':
    unittest.main()
