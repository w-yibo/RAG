"""
Gastric Cancer Clinical Guidelines RAG Q&A System Startup Script
"""
import os
import sys
import subprocess
from pathlib import Path

def check_dependencies():
    """Check if dependencies are installed"""
    try:
        import streamlit
        import sentence_transformers
        import faiss
        import PyPDF2
        import fitz
        print("✅ All dependencies installed")
        return True
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("Please run: pip install -r requirements.txt")
        return False

def create_directories():
    """Create necessary directories"""
    directories = ["data", "data/pdfs", "vector_db", "logs"]
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
    print("✅ Directory structure created")

def main():
    """Main function"""
    print("🏥 Gastric Cancer Clinical Guidelines RAG Q&A System")
    print("=" * 50)
    
    # Check dependencies
    if not check_dependencies():
        sys.exit(1)
    
    # Create directories
    create_directories()
    
    # Start application
    print("🚀 Starting application...")
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", "app.py",
            "--server.port", "8501",
            "--server.address", "0.0.0.0"
        ])
    except KeyboardInterrupt:
        print("\n👋 Application stopped")
    except Exception as e:
        print(f"❌ Startup failed: {e}")

if __name__ == "__main__":
    main()
