"""
Text splitting utilities for document chunking.
Implements various strategies for splitting documents into manageable chunks.
"""

import re
import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    """Represents a text chunk with metadata."""
    content: str
    chunk_id: str
    source_file: str
    department: str
    chunk_index: int
    start_char: int
    end_char: int
    metadata: Dict[str, Any] = None


class TextSplitter:
    """Handles splitting documents into chunks for vector storage."""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initialize text splitter.
        
        Args:
            chunk_size: Maximum size of each chunk in characters
            chunk_overlap: Number of characters to overlap between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Patterns for splitting
        self.sentence_endings = r'[.!?]+'
        self.paragraph_breaks = r'\n\s*\n'
        self.section_headers = r'^#{1,6}\s+.*$'
    
    def split_document(self, document: Dict[str, Any]) -> List[Chunk]:
        """
        Split a document into chunks.
        
        Args:
            document: Document dictionary with content and metadata
            
        Returns:
            List of Chunk objects
        """
        content = document['content']
        file_path = document['file_path']
        department = document['department']
        
        # Clean and preprocess text
        content = self._preprocess_text(content)
        
        # Try different splitting strategies
        chunks = self._split_by_paragraphs(content, file_path, department)
        
        if not chunks:
            # Fallback to character-based splitting
            chunks = self._split_by_characters(content, file_path, department)
        
        # Post-process chunks
        chunks = self._postprocess_chunks(chunks)
        
        logger.info(f"Split document {file_path} into {len(chunks)} chunks")
        return chunks
    
    def _preprocess_text(self, text: str) -> str:
        """Clean and preprocess text before splitting."""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters that might interfere with splitting
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]', '', text)
        
        # Normalize line breaks
        text = re.sub(r'\r\n', '\n', text)
        text = re.sub(r'\r', '\n', text)
        
        return text.strip()
    
    def _split_by_paragraphs(self, text: str, file_path: str, department: str) -> List[Chunk]:
        """Split text by paragraphs, respecting chunk size limits."""
        chunks = []
        
        # Split by double line breaks (paragraphs)
        paragraphs = re.split(self.paragraph_breaks, text)
        
        current_chunk = ""
        chunk_index = 0
        start_char = 0
        
        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            
            # If adding this paragraph would exceed chunk size, finalize current chunk
            if current_chunk and len(current_chunk) + len(paragraph) + 1 > self.chunk_size:
                if current_chunk:
                    chunk = self._create_chunk(
                        current_chunk, file_path, department, 
                        chunk_index, start_char, start_char + len(current_chunk)
                    )
                    chunks.append(chunk)
                    chunk_index += 1
                
                # Start new chunk with overlap
                current_chunk = self._get_overlap_text(current_chunk) + paragraph
                start_char = start_char + len(current_chunk) - len(paragraph)
            else:
                if current_chunk:
                    current_chunk += "\n\n" + paragraph
                else:
                    current_chunk = paragraph
        
        # Add final chunk
        if current_chunk:
            chunk = self._create_chunk(
                current_chunk, file_path, department,
                chunk_index, start_char, start_char + len(current_chunk)
            )
            chunks.append(chunk)
        
        return chunks
    
    def _split_by_characters(self, text: str, file_path: str, department: str) -> List[Chunk]:
        """Fallback: split text by character count."""
        chunks = []
        chunk_index = 0
        
        for i in range(0, len(text), self.chunk_size - self.chunk_overlap):
            end = min(i + self.chunk_size, len(text))
            chunk_text = text[i:end]
            
            # Try to end at sentence boundary
            if end < len(text):
                chunk_text = self._adjust_chunk_boundary(chunk_text, text[end:])
            
            chunk = self._create_chunk(
                chunk_text, file_path, department,
                chunk_index, i, i + len(chunk_text)
            )
            chunks.append(chunk)
            chunk_index += 1
        
        return chunks
    
    def _adjust_chunk_boundary(self, chunk_text: str, next_text: str) -> str:
        """Adjust chunk boundary to end at sentence boundary when possible."""
        # Look for sentence endings in the last 200 characters
        search_text = chunk_text[-200:]
        sentence_endings = list(re.finditer(self.sentence_endings, search_text))
        
        if sentence_endings:
            # Find the last sentence ending
            last_ending = sentence_endings[-1]
            # Adjust chunk to end after the sentence
            adjusted_length = len(chunk_text) - 200 + last_ending.end()
            return chunk_text[:adjusted_length]
        
        return chunk_text
    
    def _get_overlap_text(self, previous_chunk: str) -> str:
        """Get overlap text from previous chunk."""
        if not previous_chunk:
            return ""
        
        # Take the last chunk_overlap characters
        overlap = previous_chunk[-self.chunk_overlap:] if len(previous_chunk) > self.chunk_overlap else previous_chunk
        
        # Try to start at word boundary
        words = overlap.split()
        if len(words) > 1:
            # Skip first word to avoid partial words
            return " ".join(words[1:]) + " "
        
        return overlap
    
    def _create_chunk(self, content: str, file_path: str, department: str, 
                     chunk_index: int, start_char: int, end_char: int) -> Chunk:
        """Create a Chunk object with metadata."""
        chunk_id = f"{Path(file_path).stem}_{chunk_index}"
        
        # Extract metadata from content
        metadata = self._extract_chunk_metadata(content)
        
        return Chunk(
            content=content.strip(),
            chunk_id=chunk_id,
            source_file=file_path,
            department=department,
            chunk_index=chunk_index,
            start_char=start_char,
            end_char=end_char,
            metadata=metadata
        )
    
    def _extract_chunk_metadata(self, content: str) -> Dict[str, Any]:
        """Extract metadata from chunk content."""
        metadata = {}
        
        # Check for headers
        headers = re.findall(self.section_headers, content, re.MULTILINE)
        if headers:
            metadata['headers'] = [h.strip('# ').strip() for h in headers]
        
        # Check for lists
        list_items = re.findall(r'^\s*[-*+]\s+', content, re.MULTILINE)
        if list_items:
            metadata['has_lists'] = True
        
        # Check for code blocks
        code_blocks = re.findall(r'```[\s\S]*?```', content)
        if code_blocks:
            metadata['has_code'] = True
        
        # Check for contact information
        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        emails = re.findall(email_pattern, content)
        if emails:
            metadata['emails'] = emails
        
        # Check for phone numbers
        phone_pattern = r'\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}'
        phones = re.findall(phone_pattern, content)
        if phones:
            metadata['phones'] = phones
        
        return metadata
    
    def _postprocess_chunks(self, chunks: List[Chunk]) -> List[Chunk]:
        """Post-process chunks to ensure quality."""
        processed_chunks = []
        
        for chunk in chunks:
            # Skip very short chunks (less than 50 characters)
            if len(chunk.content) < 50:
                continue
            
            # Skip chunks that are mostly whitespace
            if len(chunk.content.strip()) < 20:
                continue
            
            # Clean up chunk content
            chunk.content = self._clean_chunk_content(chunk.content)
            
            processed_chunks.append(chunk)
        
        return processed_chunks
    
    def _clean_chunk_content(self, content: str) -> str:
        """Clean up chunk content."""
        # Remove excessive whitespace
        content = re.sub(r'\s+', ' ', content)
        
        # Remove leading/trailing whitespace
        content = content.strip()
        
        # Ensure proper sentence endings
        if content and not content.endswith(('.', '!', '?', ':')):
            content += '.'
        
        return content


# Import Path for the create_chunk method
from pathlib import Path
