"""
Configuration settings for the Employee Onboarding RAG System
"""
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# API Keys
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
HUGGINGFACE_API_KEY = os.getenv("HUGGINGFACE_API_KEY", "")

# Vector Database Configuration
CHROMA_PERSIST_DIRECTORY = os.getenv("CHROMA_PERSIST_DIRECTORY", "./chroma_db")

# Model Configuration
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-3.5-turbo")

# Document Processing
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
MAX_CHUNKS_PER_QUERY = 5

# RAG Configuration
SIMILARITY_THRESHOLD = 0.7
MAX_TOKENS = 1000
TEMPERATURE = 0.1

# Department categories for organization
DEPARTMENTS = [
    "HR",
    "Process", 
    "Software",
    "Security",
    "Safety",
    "Quality",
    "Finance",
    "Operations",
    "Research",
    "Legal"
]
