"""
PDF Document Processor
Responsible for PDF document parsing, chunking, and preprocessing
"""
import os
import fitz  # PyMuPDF
import PyPDF2
from pathlib import Path
from typing import List, Dict, Any, Optional
from loguru import logger
import re
import jieba

from config import PDF_CONFIG, CHUNK_CONFIG, LOGGING_CONFIG

# Configure logging
logger.add(
    LOGGING_CONFIG["file"],
    level=LOGGING_CONFIG["level"],
    format=LOGGING_CONFIG["format"],
    rotation=LOGGING_CONFIG["rotation"],
    retention=LOGGING_CONFIG["retention"]
)

class PDFProcessor:
    """PDF document processor"""
    
    def __init__(self):
        self.chunk_size = CHUNK_CONFIG["chunk_size"]
        self.chunk_overlap = CHUNK_CONFIG["chunk_overlap"]
        self.min_chunk_size = CHUNK_CONFIG["min_chunk_size"]
        
    def extract_text_from_pdf(self, pdf_path: str) -> Dict[str, Any]:
        """
        Extract text content from PDF
        
        Args:
            pdf_path: PDF file path
            
        Returns:
            Dictionary containing text content and metadata
        """
        try:
            # Use PyMuPDF to extract text
            doc = fitz.open(pdf_path)
            text_content = []
            page_metadata = []
            
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                text = page.get_text()
                
                if text.strip():  # Only keep pages with content
                    text_content.append(text)
                    page_metadata.append({
                        "page_number": page_num + 1,
                        "char_count": len(text),
                        "word_count": len(text.split())
                    })
            
            doc.close()
            
            # Merge all page text
            full_text = "\n\n".join(text_content)
            
            return {
                "text": full_text,
                "page_count": len(page_metadata),
                "page_metadata": page_metadata,
                "total_chars": len(full_text),
                "file_name": Path(pdf_path).name
            }
            
        except Exception as e:
            logger.error(f"PDF text extraction failed: {pdf_path}, error: {str(e)}")
            raise
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text
        
        Args:
            text: Original text
            
        Returns:
            Cleaned text
        """
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep Chinese punctuation
        text = re.sub(r'[^\u4e00-\u9fff\w\s.,;:!?()（）【】《》""''、，。；：！？]', '', text)
        
        # Normalize line breaks
        text = re.sub(r'\n+', '\n', text)
        
        return text.strip()
    
    def split_text_into_chunks(self, text: str, metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Split text into chunks
        
        Args:
            text: Text to split
            metadata: Document metadata
            
        Returns:
            List of chunks
        """
        # Clean text
        clean_text = self.clean_text(text)
        
        # Split by sentences (Chinese period, question mark, exclamation mark)
        sentences = re.split(r'[。！？.!?]', clean_text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        chunks = []
        current_chunk = ""
        current_length = 0
        chunk_id = 0
        
        for sentence in sentences:
            sentence_length = len(sentence)
            
            # If current chunk plus new sentence exceeds size limit
            if current_length + sentence_length > self.chunk_size and current_chunk:
                # Save current chunk
                if current_length >= self.min_chunk_size:
                    chunks.append(self._create_chunk(
                        current_chunk, chunk_id, metadata
                    ))
                    chunk_id += 1
                
                # Start new chunk, keep overlap portion
                overlap_text = self._get_overlap_text(current_chunk)
                current_chunk = overlap_text + sentence
                current_length = len(current_chunk)
            else:
                current_chunk += sentence
                current_length += sentence_length
        
        # Process last chunk
        if current_chunk and current_length >= self.min_chunk_size:
            chunks.append(self._create_chunk(current_chunk, chunk_id, metadata))
        
        logger.info(f"Text splitting completed, generated {len(chunks)} chunks")
        return chunks
    
    def _get_overlap_text(self, text: str) -> str:
        """Get overlap text"""
        if len(text) <= self.chunk_overlap:
            return text
        return text[-self.chunk_overlap:]
    
    def _create_chunk(self, text: str, chunk_id: int, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Create chunk object"""
        return {
            "chunk_id": chunk_id,
            "text": text,
            "char_count": len(text),
            "word_count": len(text.split()),
            "file_name": metadata.get("file_name", ""),
            "page_count": metadata.get("page_count", 0),
            "metadata": metadata
        }
    
    def process_pdf(self, pdf_path: str) -> List[Dict[str, Any]]:
        """
        Complete PDF file processing workflow
        
        Args:
            pdf_path: PDF file path
            
        Returns:
            List of processed chunks
        """
        logger.info(f"Starting to process PDF file: {pdf_path}")
        
        # Check if file exists
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file does not exist: {pdf_path}")
        
        # Check file size
        file_size = os.path.getsize(pdf_path)
        if file_size > PDF_CONFIG["max_file_size"]:
            raise ValueError(f"File too large: {file_size} bytes > {PDF_CONFIG['max_file_size']} bytes")
        
        # Extract text
        text_data = self.extract_text_from_pdf(pdf_path)
        
        # Split text
        chunks = self.split_text_into_chunks(text_data["text"], text_data)
        
        logger.info(f"PDF processing completed: {pdf_path}, generated {len(chunks)} chunks")
        return chunks

def main():
    """Test function"""
    processor = PDFProcessor()
    
    # Test PDF processing
    test_pdf = "test.pdf"  # Replace with actual PDF path
    if os.path.exists(test_pdf):
        try:
            chunks = processor.process_pdf(test_pdf)
            print(f"Successfully processed PDF, generated {len(chunks)} chunks")
            for i, chunk in enumerate(chunks[:3]):  # Show first 3 chunks
                print(f"Chunk {i+1}: {chunk['text'][:100]}...")
        except Exception as e:
            print(f"Processing failed: {str(e)}")
    else:
        print("Test PDF file does not exist")

if __name__ == "__main__":
    main()
