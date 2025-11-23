"""
Vector Storage and Retrieval System
Responsible for document vectorization, storage, and similarity retrieval
"""
import os
import pickle
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from sentence_transformers import SentenceTransformer
import faiss
from loguru import logger
import json

from config import (
    VECTOR_DB_DIR, 
    EMBEDDING_CONFIG, 
    RETRIEVAL_CONFIG,
    LOGGING_CONFIG
)

# Configure logging
logger.add(
    LOGGING_CONFIG["file"],
    level=LOGGING_CONFIG["level"],
    format=LOGGING_CONFIG["format"],
    rotation=LOGGING_CONFIG["rotation"],
    retention=LOGGING_CONFIG["retention"]
)

class VectorStore:
    """Vector storage and retrieval class"""
    
    def __init__(self):
        self.embedding_model = None
        self.index = None
        self.chunks_metadata = []
        self.dimension = EMBEDDING_CONFIG["dimension"]
        self.batch_size = EMBEDDING_CONFIG["batch_size"]
        self.top_k = RETRIEVAL_CONFIG["top_k"]
        self.similarity_threshold = RETRIEVAL_CONFIG["similarity_threshold"]
        
        # Initialize embedding model
        self._load_embedding_model()
        
        # Load or create vector index
        self._load_or_create_index()
    
    def _load_embedding_model(self):
        """Load embedding model"""
        try:
            logger.info(f"Loading embedding model: {EMBEDDING_CONFIG['model_name']}")
            self.embedding_model = SentenceTransformer(
                EMBEDDING_CONFIG["model_name"]
            )
            logger.info("Embedding model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load embedding model: {str(e)}")
            raise
    
    def _load_or_create_index(self):
        """Load or create FAISS index"""
        index_path = VECTOR_DB_DIR / "faiss_index.bin"
        metadata_path = VECTOR_DB_DIR / "chunks_metadata.json"
        
        if index_path.exists() and metadata_path.exists():
            try:
                # Load existing index
                self.index = faiss.read_index(str(index_path))
                with open(metadata_path, 'r', encoding='utf-8') as f:
                    self.chunks_metadata = json.load(f)
                logger.info(f"Successfully loaded existing index with {self.index.ntotal} vectors")
            except Exception as e:
                logger.warning(f"Failed to load existing index: {str(e)}, creating new index")
                self._create_new_index()
        else:
            self._create_new_index()
    
    def _create_new_index(self):
        """Create new FAISS index"""
        self.index = faiss.IndexFlatIP(self.dimension)  # Use inner product similarity
        self.chunks_metadata = []
        logger.info("Created new FAISS index")
    
    def _save_index(self):
        """Save index and metadata"""
        try:
            # Save FAISS index
            index_path = VECTOR_DB_DIR / "faiss_index.bin"
            faiss.write_index(self.index, str(index_path))
            
            # Save metadata
            metadata_path = VECTOR_DB_DIR / "chunks_metadata.json"
            with open(metadata_path, 'w', encoding='utf-8') as f:
                json.dump(self.chunks_metadata, f, ensure_ascii=False, indent=2)
            
            logger.info(f"Index and metadata saved to {VECTOR_DB_DIR}")
        except Exception as e:
            logger.error(f"Failed to save index: {str(e)}")
            raise
    
    def add_chunks(self, chunks: List[Dict[str, Any]]) -> bool:
        """
        Add chunks to vector store
        
        Args:
            chunks: List of chunks
            
        Returns:
            Whether the addition was successful
        """
        try:
            if not chunks:
                logger.warning("No chunks to add")
                return False
            
            # Extract text
            texts = [chunk["text"] for chunk in chunks]
            
            # Generate embedding vectors
            logger.info(f"Starting to generate embeddings for {len(texts)} chunks")
            embeddings = self.embedding_model.encode(
                texts, 
                batch_size=self.batch_size,
                show_progress_bar=True,
                convert_to_numpy=True
            )
            
            # Normalize vectors (for cosine similarity)
            embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
            
            # Add to FAISS index
            self.index.add(embeddings.astype('float32'))
            
            # Save metadata
            for chunk in chunks:
                self.chunks_metadata.append({
                    "chunk_id": chunk["chunk_id"],
                    "text": chunk["text"],
                    "file_name": chunk["file_name"],
                    "page_count": chunk["page_count"],
                    "char_count": chunk["char_count"],
                    "word_count": chunk["word_count"],
                    "metadata": chunk["metadata"]
                })
            
            # Save index
            self._save_index()
            
            logger.info(f"Successfully added {len(chunks)} chunks to vector store")
            return True
            
        except Exception as e:
            logger.error(f"Failed to add chunks: {str(e)}")
            return False
    
    def search(self, query: str, top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Search for relevant documents
        
        Args:
            query: Query text
            top_k: Number of results to return
            
        Returns:
            List of relevant documents
        """
        try:
            if self.index.ntotal == 0:
                logger.warning("Vector store is empty")
                return []
            
            top_k = top_k or self.top_k
            
            # Generate query vector
            query_embedding = self.embedding_model.encode([query])
            query_embedding = query_embedding / np.linalg.norm(query_embedding, axis=1, keepdims=True)
            
            # Search for similar vectors
            scores, indices = self.index.search(
                query_embedding.astype('float32'), 
                min(top_k, self.index.ntotal)
            )
            
            # Build results
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < len(self.chunks_metadata):
                    chunk_metadata = self.chunks_metadata[idx]
                    
                    # Apply similarity threshold
                    if score >= self.similarity_threshold:
                        results.append({
                            "chunk_id": chunk_metadata["chunk_id"],
                            "text": chunk_metadata["text"],
                            "score": float(score),
                            "file_name": chunk_metadata["file_name"],
                            "page_count": chunk_metadata["page_count"],
                            "char_count": chunk_metadata["char_count"],
                            "word_count": chunk_metadata["word_count"],
                            "metadata": chunk_metadata["metadata"]
                        })
            
            # Sort by similarity
            results.sort(key=lambda x: x["score"], reverse=True)
            
            logger.info(f"Search completed, found {len(results)} relevant documents")
            return results
            
        except Exception as e:
            logger.error(f"Search failed: {str(e)}")
            return []
    
    def get_chunk_by_id(self, chunk_id: int) -> Optional[Dict[str, Any]]:
        """
        Get chunk by chunk_id
        
        Args:
            chunk_id: Chunk ID
            
        Returns:
            Chunk information or None
        """
        for chunk in self.chunks_metadata:
            if chunk["chunk_id"] == chunk_id:
                return chunk
        return None
    
    def get_stats(self) -> Dict[str, Any]:
        """Get vector store statistics"""
        return {
            "total_chunks": self.index.ntotal if self.index else 0,
            "dimension": self.dimension,
            "model_name": EMBEDDING_CONFIG["model_name"],
            "similarity_threshold": self.similarity_threshold,
            "top_k": self.top_k
        }
    
    def clear(self):
        """Clear vector store"""
        self._create_new_index()
        self._save_index()
        logger.info("Vector store cleared")

def main():
    """Test function"""
    # Create vector store
    vector_store = VectorStore()
    
    # Test search
    query = "Gastric cancer diagnostic criteria"
    results = vector_store.search(query)
    
    print(f"Search query: {query}")
    print(f"Found {len(results)} relevant documents")
    
    for i, result in enumerate(results[:3]):
        print(f"\nResult {i+1}:")
        print(f"Similarity: {result['score']:.4f}")
        print(f"File: {result['file_name']}")
        print(f"Content: {result['text'][:100]}...")

if __name__ == "__main__":
    main()
