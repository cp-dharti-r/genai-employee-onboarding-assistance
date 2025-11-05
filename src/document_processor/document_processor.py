"""
Main document processor that orchestrates loading and splitting of documents.
"""

import logging
from typing import List, Dict, Any
from pathlib import Path

from .document_loader import DocumentLoader
from .text_splitter import TextSplitter, Chunk

logger = logging.getLogger(__name__)


class DocumentProcessor:
    """Main document processor that handles loading and splitting documents."""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initialize document processor.
        
        Args:
            chunk_size: Maximum size of each chunk in characters
            chunk_overlap: Number of characters to overlap between chunks
        """
        self.document_loader = DocumentLoader()
        self.text_splitter = TextSplitter(chunk_size, chunk_overlap)
    
    def process_document(self, file_path: str) -> List[Chunk]:
        """
        Process a single document.
        
        Args:
            file_path: Path to the document file
            
        Returns:
            List of Chunk objects
        """
        try:
            # Load document
            document = self.document_loader.load_document(file_path)
            logger.info(f"Loaded document: {file_path}")
            
            # Split into chunks
            chunks = self.text_splitter.split_document(document)
            logger.info(f"Created {len(chunks)} chunks from {file_path}")
            
            return chunks
            
        except Exception as e:
            logger.error(f"Error processing document {file_path}: {str(e)}")
            raise
    
    def process_directory(self, directory_path: str, recursive: bool = True) -> List[Chunk]:
        """
        Process all documents in a directory.
        
        Args:
            directory_path: Path to the directory
            recursive: Whether to search subdirectories
            
        Returns:
            List of all Chunk objects from all documents
        """
        all_chunks = []
        
        try:
            # Load all documents
            documents = self.document_loader.load_directory(directory_path, recursive)
            logger.info(f"Loaded {len(documents)} documents from {directory_path}")
            
            # Process each document
            for document in documents:
                try:
                    chunks = self.text_splitter.split_document(document)
                    all_chunks.extend(chunks)
                    logger.info(f"Processed {document['file_name']}: {len(chunks)} chunks")
                except Exception as e:
                    logger.error(f"Error processing {document['file_name']}: {str(e)}")
                    continue
            
            logger.info(f"Total chunks created: {len(all_chunks)}")
            return all_chunks
            
        except Exception as e:
            logger.error(f"Error processing directory {directory_path}: {str(e)}")
            raise
    
    def process_multiple_directories(self, directory_paths: List[str], recursive: bool = True) -> List[Chunk]:
        """
        Process documents from multiple directories.
        
        Args:
            directory_paths: List of directory paths
            recursive: Whether to search subdirectories
            
        Returns:
            List of all Chunk objects from all directories
        """
        all_chunks = []
        
        for directory_path in directory_paths:
            try:
                chunks = self.process_directory(directory_path, recursive)
                all_chunks.extend(chunks)
                logger.info(f"Processed directory {directory_path}: {len(chunks)} chunks")
            except Exception as e:
                logger.error(f"Error processing directory {directory_path}: {str(e)}")
                continue
        
        logger.info(f"Total chunks from all directories: {len(all_chunks)}")
        return all_chunks
    
    def get_chunk_statistics(self, chunks: List[Chunk]) -> Dict[str, Any]:
        """
        Get statistics about the processed chunks.
        
        Args:
            chunks: List of Chunk objects
            
        Returns:
            Dictionary with chunk statistics
        """
        if not chunks:
            return {}
        
        # Basic statistics
        total_chunks = len(chunks)
        total_characters = sum(len(chunk.content) for chunk in chunks)
        avg_chunk_size = total_characters / total_chunks if total_chunks > 0 else 0
        
        # Department distribution
        department_counts = {}
        for chunk in chunks:
            dept = chunk.department
            department_counts[dept] = department_counts.get(dept, 0) + 1
        
        # File distribution
        file_counts = {}
        for chunk in chunks:
            file_name = Path(chunk.source_file).name
            file_counts[file_name] = file_counts.get(file_name, 0) + 1
        
        # Chunk size distribution
        chunk_sizes = [len(chunk.content) for chunk in chunks]
        min_size = min(chunk_sizes) if chunk_sizes else 0
        max_size = max(chunk_sizes) if chunk_sizes else 0
        
        return {
            'total_chunks': total_chunks,
            'total_characters': total_characters,
            'average_chunk_size': round(avg_chunk_size, 2),
            'min_chunk_size': min_size,
            'max_chunk_size': max_size,
            'department_distribution': department_counts,
            'file_distribution': file_counts
        }
    
    def filter_chunks_by_department(self, chunks: List[Chunk], department: str) -> List[Chunk]:
        """
        Filter chunks by department.
        
        Args:
            chunks: List of Chunk objects
            department: Department to filter by
            
        Returns:
            Filtered list of Chunk objects
        """
        return [chunk for chunk in chunks if chunk.department.upper() == department.upper()]
    
    def filter_chunks_by_file(self, chunks: List[Chunk], file_name: str) -> List[Chunk]:
        """
        Filter chunks by source file.
        
        Args:
            chunks: List of Chunk objects
            file_name: File name to filter by
            
        Returns:
            Filtered list of Chunk objects
        """
        return [chunk for chunk in chunks if Path(chunk.source_file).name == file_name]
    
    def search_chunks_by_content(self, chunks: List[Chunk], search_term: str, case_sensitive: bool = False) -> List[Chunk]:
        """
        Search chunks by content.
        
        Args:
            chunks: List of Chunk objects
            search_term: Term to search for
            case_sensitive: Whether search should be case sensitive
            
        Returns:
            List of Chunk objects containing the search term
        """
        if not case_sensitive:
            search_term = search_term.lower()
        
        matching_chunks = []
        for chunk in chunks:
            content = chunk.content if case_sensitive else chunk.content.lower()
            if search_term in content:
                matching_chunks.append(chunk)
        
        return matching_chunks
