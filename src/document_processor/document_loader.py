"""
Document loader for various file formats.
Supports text, markdown, PDF, and other document types.
"""

import os
import logging
from typing import List, Dict, Any
from pathlib import Path

# Document processing libraries
import PyPDF2
from docx import Document
from bs4 import BeautifulSoup
import markdown

logger = logging.getLogger(__name__)


class DocumentLoader:
    """Handles loading and parsing of various document formats."""
    
    def __init__(self):
        self.supported_formats = {
            '.txt': self._load_text,
            '.md': self._load_markdown,
            '.pdf': self._load_pdf,
            '.docx': self._load_docx,
            '.html': self._load_html,
            '.htm': self._load_html
        }
    
    def load_document(self, file_path: str) -> Dict[str, Any]:
        """
        Load a document from file path.
        
        Args:
            file_path: Path to the document file
            
        Returns:
            Dictionary containing document content and metadata
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        file_extension = file_path.suffix.lower()
        
        if file_extension not in self.supported_formats:
            raise ValueError(f"Unsupported file format: {file_extension}")
        
        try:
            content = self.supported_formats[file_extension](file_path)
            
            return {
                'content': content,
                'file_path': str(file_path),
                'file_name': file_path.name,
                'file_extension': file_extension,
                'file_size': file_path.stat().st_size,
                'department': self._extract_department(file_path)
            }
        except Exception as e:
            logger.error(f"Error loading document {file_path}: {str(e)}")
            raise
    
    def load_directory(self, directory_path: str, recursive: bool = True) -> List[Dict[str, Any]]:
        """
        Load all supported documents from a directory.
        
        Args:
            directory_path: Path to the directory
            recursive: Whether to search subdirectories
            
        Returns:
            List of document dictionaries
        """
        directory_path = Path(directory_path)
        documents = []
        
        if not directory_path.exists():
            logger.warning(f"Directory not found: {directory_path}")
            return documents
        
        pattern = "**/*" if recursive else "*"
        
        for file_path in directory_path.glob(pattern):
            if file_path.is_file() and file_path.suffix.lower() in self.supported_formats:
                try:
                    doc = self.load_document(str(file_path))
                    documents.append(doc)
                    logger.info(f"Loaded document: {file_path}")
                except Exception as e:
                    logger.error(f"Failed to load {file_path}: {str(e)}")
        
        return documents
    
    def _load_text(self, file_path: Path) -> str:
        """Load plain text file."""
        with open(file_path, 'r', encoding='utf-8') as file:
            return file.read()
    
    def _load_markdown(self, file_path: Path) -> str:
        """Load markdown file and convert to plain text."""
        with open(file_path, 'r', encoding='utf-8') as file:
            content = file.read()
        
        # Convert markdown to HTML first, then extract text
        html = markdown.markdown(content)
        soup = BeautifulSoup(html, 'html.parser')
        return soup.get_text()
    
    def _load_pdf(self, file_path: Path) -> str:
        """Load PDF file and extract text."""
        text = ""
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
        except Exception as e:
            logger.error(f"Error reading PDF {file_path}: {str(e)}")
            raise
        
        return text.strip()
    
    def _load_docx(self, file_path: Path) -> str:
        """Load DOCX file and extract text."""
        try:
            doc = Document(file_path)
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text.strip()
        except Exception as e:
            logger.error(f"Error reading DOCX {file_path}: {str(e)}")
            raise
    
    def _load_html(self, file_path: Path) -> str:
        """Load HTML file and extract text."""
        with open(file_path, 'r', encoding='utf-8') as file:
            content = file.read()
        
        soup = BeautifulSoup(content, 'html.parser')
        return soup.get_text()
    
    def _extract_department(self, file_path: Path) -> str:
        """Extract department from file path."""
        # Look for department in the path
        path_parts = file_path.parts
        
        # Common department names
        departments = [
            'hr', 'human_resources', 'process', 'manufacturing',
            'software', 'it', 'security', 'safety', 'quality',
            'finance', 'operations', 'research', 'legal'
        ]
        
        for part in path_parts:
            if part.lower() in departments:
                return part.upper()
        
        # Default to 'GENERAL' if no department found
        return 'GENERAL'
