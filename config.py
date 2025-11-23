"""
Gastric Cancer Clinical Guidelines RAG System Configuration File
"""
import os
from pathlib import Path
from typing import List, Dict, Any

# Project root directory
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
VECTOR_DB_DIR = PROJECT_ROOT / "vector_db"
LOGS_DIR = PROJECT_ROOT / "logs"

# Create necessary directories
for dir_path in [DATA_DIR, VECTOR_DB_DIR, LOGS_DIR]:
    dir_path.mkdir(exist_ok=True)

# PDF file configuration
PDF_CONFIG = {
    "upload_dir": DATA_DIR / "pdfs",
    "supported_formats": [".pdf"],
    "max_file_size": 50 * 1024 * 1024,  # 50MB
}

# Document chunking configuration
CHUNK_CONFIG = {
    "chunk_size": 1000,  # Number of characters per chunk
    "chunk_overlap": 200,  # Overlapping characters between chunks
    "min_chunk_size": 100,  # Minimum chunk size
}

# Vectorization configuration
EMBEDDING_CONFIG = {
    "model_name": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "dimension": 384,
    "batch_size": 32,
}

# Retrieval configuration
RETRIEVAL_CONFIG = {
    "top_k": 5,  # Retrieve top-k relevant documents
    "similarity_threshold": 0.7,  # Similarity threshold
    "rerank": True,  # Whether to rerank
}

# LLM configuration
LLM_CONFIG = {
    "model_name": "gpt-4o-mini", 
    "temperature": 0.1,  
    "max_completion_tokens": 4000,
    "top_p": 0.9,
    "api_key": "YOUR_OPENAI_API_KEY", 
    "base_url": "https://api.openai.com/v1",  # OpenAI API URL
}
# System prompt template
SYSTEM_PROMPT_TEMPLATE = """
You are a professional oncology doctor assistant specializing in answering clinical questions about gastric cancer.

Please answer user questions accurately and professionally based on the provided clinical guideline evidence.

Answer requirements:
1. Ensure accuracy and authority of answers based on provided evidence materials
2. Use professional medical terminology while keeping it understandable
3. Clearly state if evidence is insufficient
4. Provide specific treatment recommendations and precautions
5. Cite specific guideline sources
"""

# UI configuration
UI_CONFIG = {
    "title": "Gastric Cancer Clinical Guidelines RAG Q&A System",
    "description": "Intelligent Q&A system based on authoritative clinical guidelines",
    "max_question_length": 500,
    "show_evidence": True,
    "show_confidence": True,
}

# Logging configuration
LOGGING_CONFIG = {
    "level": "INFO",
    "format": "{time:YYYY-MM-DD HH:mm:ss} | {level} | {name}:{function}:{line} - {message}",
    "file": LOGS_DIR / "rag_system.log",
    "rotation": "1 day",
    "retention": "30 days",
}
