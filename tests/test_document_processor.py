"""
Tests for document processing functionality.
"""

import unittest
import tempfile
import os
from pathlib import Path
import sys

# Add src to Python path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from document_processor import DocumentProcessor, DocumentLoader, TextSplitter


class TestDocumentLoader(unittest.TestCase):
    """Test document loader functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.loader = DocumentLoader()
        self.temp_dir = tempfile.mkdtemp()
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir)
    
    def test_load_text_file(self):
        """Test loading a text file."""
        # Create test file
        test_file = Path(self.temp_dir) / "test.txt"
        test_content = "This is a test document.\nIt has multiple lines."
        test_file.write_text(test_content)
        
        # Load document
        doc = self.loader.load_document(str(test_file))
        
        self.assertEqual(doc['content'], test_content)
        self.assertEqual(doc['file_extension'], '.txt')
        self.assertEqual(doc['file_name'], 'test.txt')
    
    def test_load_markdown_file(self):
        """Test loading a markdown file."""
        # Create test markdown file
        test_file = Path(self.temp_dir) / "test.md"
        test_content = """# Test Document
        
This is a **test** document with *markdown* formatting.

## Section 2

- Item 1
- Item 2
"""
        test_file.write_text(test_content)
        
        # Load document
        doc = self.loader.load_document(str(test_file))
        
        # Check that markdown is converted to plain text
        self.assertIn("Test Document", doc['content'])
        self.assertIn("test document", doc['content'])
        self.assertEqual(doc['file_extension'], '.md')
    
    def test_extract_department(self):
        """Test department extraction from file path."""
        # Test with department in path
        test_file = Path(self.temp_dir) / "hr" / "test.txt"
        test_file.parent.mkdir()
        test_file.write_text("HR content")
        
        doc = self.loader.load_document(str(test_file))
        self.assertEqual(doc['department'], 'HR')
    
    def test_unsupported_format(self):
        """Test handling of unsupported file format."""
        test_file = Path(self.temp_dir) / "test.xyz"
        test_file.write_text("content")
        
        with self.assertRaises(ValueError):
            self.loader.load_document(str(test_file))


class TestTextSplitter(unittest.TestCase):
    """Test text splitting functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.splitter = TextSplitter(chunk_size=100, chunk_overlap=20)
    
    def test_split_simple_text(self):
        """Test splitting simple text."""
        text = "This is a test document. " * 10  # Create long text
        chunks = self.splitter._split_by_characters(text, "test.txt", "TEST")
        
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk.content) <= 100 for chunk in chunks))
    
    def test_split_by_paragraphs(self):
        """Test splitting by paragraphs."""
        text = """First paragraph with some content.

Second paragraph with more content.

Third paragraph with even more content."""
        
        chunks = self.splitter._split_by_paragraphs(text, "test.txt", "TEST")
        
        self.assertGreater(len(chunks), 0)
        for chunk in chunks:
            self.assertIsInstance(chunk.content, str)
            self.assertGreater(len(chunk.content), 0)
    
    def test_chunk_metadata(self):
        """Test chunk metadata extraction."""
        text = """# Header 1
Some content with email@example.com and phone (555) 123-4567.

- List item 1
- List item 2
"""
        
        chunks = self.splitter._split_by_paragraphs(text, "test.txt", "TEST")
        
        if chunks:
            chunk = chunks[0]
            self.assertIsNotNone(chunk.metadata)
            self.assertIn('headers', chunk.metadata)
            self.assertIn('emails', chunk.metadata)
            self.assertIn('phones', chunk.metadata)


class TestDocumentProcessor(unittest.TestCase):
    """Test document processor functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.processor = DocumentProcessor(chunk_size=100, chunk_overlap=20)
        self.temp_dir = tempfile.mkdtemp()
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir)
    
    def test_process_single_document(self):
        """Test processing a single document."""
        # Create test file
        test_file = Path(self.temp_dir) / "test.txt"
        test_content = "This is a test document. " * 20  # Create long text
        test_file.write_text(test_content)
        
        # Process document
        chunks = self.processor.process_document(str(test_file))
        
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk.content) <= 100 for chunk in chunks))
    
    def test_process_directory(self):
        """Test processing a directory."""
        # Create test files
        test_dir = Path(self.temp_dir) / "test_dir"
        test_dir.mkdir()
        
        for i in range(3):
            test_file = test_dir / f"test_{i}.txt"
            test_file.write_text(f"Test content {i}. " * 10)
        
        # Process directory
        chunks = self.processor.process_directory(str(test_dir))
        
        self.assertGreater(len(chunks), 3)  # Should have multiple chunks
    
    def test_chunk_statistics(self):
        """Test chunk statistics calculation."""
        # Create test chunks
        chunks = []
        for i in range(5):
            chunk = type('Chunk', (), {
                'content': f"Test content {i}",
                'department': 'TEST',
                'source_file': f"test_{i}.txt"
            })()
            chunks.append(chunk)
        
        stats = self.processor.get_chunk_statistics(chunks)
        
        self.assertEqual(stats['total_chunks'], 5)
        self.assertIn('department_distribution', stats)
        self.assertEqual(stats['department_distribution']['TEST'], 5)


if __name__ == '__main__':
    unittest.main()
