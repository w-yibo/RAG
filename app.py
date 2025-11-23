"""
Gastric Cancer Clinical Guidelines RAG Q&A System - Streamlit Application
"""
import streamlit as st
import os
import tempfile
from pathlib import Path
from typing import List, Dict, Any
import json
from datetime import datetime
import torch
torch.classes.__path__ = []

# Import custom modules
from pdf_processor import PDFProcessor
from vector_store import VectorStore
from rag_engine import RAGEngine
from config import UI_CONFIG, LOGGING_CONFIG

# Configure page
st.set_page_config(
    page_title=UI_CONFIG["title"],
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS styles
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 3rem;
    }
    .question-box {
        background-color: #f8f9fa;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        margin: 1rem 0;
    }
    .answer-box {
        background-color: #ffffff;
        padding: 1.5rem;
        border-radius: 10px;
        border: 1px solid #e0e0e0;
        margin: 1rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .evidence-box {
        background-color: #f0f8ff;
        padding: 1rem;
        border-radius: 8px;
        border-left: 3px solid #4CAF50;
        margin: 0.5rem 0;
    }
    .confidence-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        font-size: 0.875rem;
        font-weight: 500;
    }
    .confidence-high {
        background-color: #d4edda;
        color: #155724;
    }
    .confidence-medium {
        background-color: #fff3cd;
        color: #856404;
    }
    .confidence-low {
        background-color: #f8d7da;
        color: #721c24;
    }
    .source-item {
        background-color: #f8f9fa;
        padding: 0.75rem;
        border-radius: 5px;
        margin: 0.25rem 0;
        border-left: 3px solid #007bff;
    }
    .upload-area {
        border: 2px dashed #ccc;
        border-radius: 10px;
        padding: 2rem;
        text-align: center;
        margin: 1rem 0;
    }
    .upload-area:hover {
        border-color: #1f77b4;
        background-color: #f8f9fa;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "rag_engine" not in st.session_state:
    st.session_state.rag_engine = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = []

def initialize_system():
    """Initialize system components"""
    try:
        if st.session_state.vector_store is None:
            with st.spinner("Initializing vector store..."):
                st.session_state.vector_store = VectorStore()
        
        if st.session_state.rag_engine is None:
            with st.spinner("Initializing RAG engine..."):
                st.session_state.rag_engine = RAGEngine(st.session_state.vector_store)
        
        return True
    except Exception as e:
        st.error(f"System initialization failed: {str(e)}")
        return False

def get_confidence_class(confidence: float) -> str:
    """Get CSS class name based on confidence"""
    if confidence >= 0.8:
        return "confidence-high"
    elif confidence >= 0.6:
        return "confidence-medium"
    else:
        return "confidence-low"

def display_confidence(confidence: float):
    """Display confidence"""
    confidence_class = get_confidence_class(confidence)
    confidence_text = f"{confidence:.1%}"
    
    st.markdown(f"""
    <div class="confidence-badge {confidence_class}">
        Confidence: {confidence_text}
    </div>
    """, unsafe_allow_html=True)

def display_evidence(evidence: List[Dict[str, Any]]):
    """Display evidence"""
    if not evidence:
        st.info("No relevant evidence available")
        return
    
    st.subheader("📚 Relevant Evidence")
    
    for i, doc in enumerate(evidence[:3]):  # Show at most 3 pieces of evidence
        with st.expander(f"Evidence {i+1} (Similarity: {doc['score']:.3f})", expanded=False):
            st.markdown(f"""
            <div class="evidence-box">
                <strong>Source File:</strong> {doc['file_name']}<br>
                <strong>Character Count:</strong> {doc['char_count']}<br>
                <strong>Content:</strong><br>
                {doc['text']}
            </div>
            """, unsafe_allow_html=True)

def display_sources(sources: List[Dict[str, Any]]):
    """Display source information"""
    if not sources:
        return
    
    st.subheader("📖 Source Information")
    
    for i, source in enumerate(sources):
        st.markdown(f"""
        <div class="source-item">
            <strong>Source {i+1}:</strong> {source['file_name']}<br>
            <strong>Similarity:</strong> {source['score']:.3f}<br>
            <strong>Content Preview:</strong> {source['text_preview']}
        </div>
        """, unsafe_allow_html=True)

def process_pdf_upload(uploaded_file):
    """Process PDF upload"""
    try:
        # Save uploaded file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_file_path = tmp_file.name
        
        # Process PDF
        processor = PDFProcessor()
        chunks = processor.process_pdf(tmp_file_path)
        
        # Add to vector store
        if chunks:
            success = st.session_state.vector_store.add_chunks(chunks)
            if success:
                st.success(f"Successfully processed PDF file, generated {len(chunks)} document chunks")
                st.session_state.uploaded_files.append(uploaded_file.name)
            else:
                st.error("PDF processing failed")
        else:
            st.warning("No valid content extracted from PDF file")
        
        # Clean up temporary file
        os.unlink(tmp_file_path)
        
    except Exception as e:
        st.error(f"PDF processing failed: {str(e)}")

def main():
    """Main application function"""
    # Page title
    st.markdown(f"""
    <div class="main-header">
        {UI_CONFIG["title"]}
    </div>
    <div class="sub-header">
        {UI_CONFIG["description"]}
    </div>
    """, unsafe_allow_html=True)
    
    # Initialize system
    if not initialize_system():
        st.stop()
    
    # Sidebar
    with st.sidebar:
        st.header("📁 Knowledge Base Management")
        
        # File upload
        uploaded_file = st.file_uploader(
            "Upload Gastric Cancer Clinical Guidelines PDF",
            type=['pdf'],
            help="Supports uploading PDF format clinical guideline files"
        )
        
        if uploaded_file is not None:
            if st.button("Process PDF File"):
                with st.spinner("Processing PDF file..."):
                    process_pdf_upload(uploaded_file)
        
        # Display uploaded files
        if st.session_state.uploaded_files:
            st.subheader("Uploaded Files")
            for file_name in st.session_state.uploaded_files:
                st.text(f"📄 {file_name}")
        
        # System statistics
        st.subheader("📊 System Statistics")
        stats = st.session_state.vector_store.get_stats()
        st.metric("Document Chunks", stats["total_chunks"])
        # st.metric("Vector Dimension", stats["dimension"])
        # st.metric("Similarity Threshold", f"{stats['similarity_threshold']:.2f}")
        
        # Clear knowledge base
        if st.button("🗑️ Clear Knowledge Base", type="secondary"):
            st.session_state.vector_store.clear()
            st.session_state.uploaded_files = []
            st.session_state.chat_history = []
            st.success("Knowledge base cleared")
            st.rerun()
    
    # Main interface
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("💬 Intelligent Q&A")
        
        # Question input
        question = st.text_area(
            "Please enter your question",
            placeholder="For example: What are the early diagnostic methods for gastric cancer?",
            height=100,
            max_chars=UI_CONFIG["max_question_length"]
        )
        
        # Question button
        if st.button("🔍 Ask", type="primary", use_container_width=True):
            if question.strip():
                with st.spinner("Analyzing question and retrieving relevant information..."):
                    # Process question
                    result = st.session_state.rag_engine.process_question(question)
                    
                    # Add to chat history
                    st.session_state.chat_history.append({
                        "question": question,
                        "result": result,
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    })
                    
                    # Display results
                    st.markdown(f"""
                    <div class="question-box">
                        <strong>Question:</strong> {question}
                    </div>
                    """, unsafe_allow_html=True)
                    
                    st.markdown(f"""
                    <div class="answer-box">
                        <strong>Answer:</strong><br>
                        {result['answer']}
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Display confidence
                    display_confidence(result['confidence'])
                    
                    # Display evidence
                    if UI_CONFIG["show_evidence"]:
                        display_evidence(result['evidence'])
                    
                    # Display sources
                    display_sources(result['sources'])
            else:
                st.warning("Please enter a question")
    
    with col2:
        st.header("📝 Chat History")
        
        if st.session_state.chat_history:
            for i, chat in enumerate(reversed(st.session_state.chat_history[-10:])):  # Show last 10
                with st.expander(f"Q{i+1}: {chat['question'][:50]}...", expanded=False):
                    st.text(f"Time: {chat['timestamp']}")
                    st.text(f"Confidence: {chat['result']['confidence']:.1%}")
                    st.text(f"Evidence Count: {len(chat['result']['evidence'])}")
                    
                    if st.button(f"View Details", key=f"detail_{i}"):
                        st.session_state.selected_chat = chat
        else:
            st.info("No chat history available")
    
    # Footer information
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; font-size: 0.9rem;">
        <p>⚠️ This system is for reference only. Please consult a professional doctor for specific medical decisions.</p>
        <p>🔬 Intelligent Q&A system based on authoritative clinical guidelines</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
