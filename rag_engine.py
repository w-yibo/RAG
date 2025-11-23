"""
RAG Retrieval-Augmented Generation Engine
Responsible for question understanding, document retrieval, and answer generation
"""
import re
import os
from typing import List, Dict, Any, Optional, Tuple
from loguru import logger
import json
from openai import OpenAI

from config import (
    LLM_CONFIG, 
    SYSTEM_PROMPT_TEMPLATE,
    RETRIEVAL_CONFIG,
    LOGGING_CONFIG
)
from vector_store import VectorStore

# Configure logging
logger.add(
    LOGGING_CONFIG["file"],
    level=LOGGING_CONFIG["level"],
    format=LOGGING_CONFIG["format"],
    rotation=LOGGING_CONFIG["rotation"],
    retention=LOGGING_CONFIG["retention"]
)

class RAGEngine:
    """RAG retrieval-augmented generation engine"""
    
    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store
        self.llm_config = LLM_CONFIG
        self.retrieval_config = RETRIEVAL_CONFIG

        self._init_openai_client()

    def _init_openai_client(self):
        """Initialize OpenAI client"""
        try:
            # Get API key from environment variables or config
            api_key = os.getenv("OPENAI_API_KEY") or self.llm_config.get("api_key")
            base_url = os.getenv("OPENAI_BASE_URL") or self.llm_config.get("base_url")
            
            if not api_key:
                logger.warning("OpenAI API key not found, will use mock LLM")
                self.openai_client = None
                return
            
            # Create OpenAI client
            self.openai_client = OpenAI(
                api_key=api_key,
                base_url=base_url
            )
            logger.info("OpenAI client initialized successfully")
            
        except Exception as e:
            logger.error(f"OpenAI client initialization failed: {str(e)}")
            self.openai_client = None
        
    def preprocess_question(self, question: str) -> str:
        """
        Preprocess user question
        
        Args:
            question: Original question
            
        Returns:
            Processed question
        """
        # Remove excessive whitespace
        question = re.sub(r'\s+', ' ', question.strip())
        
        # Add medical domain keywords (if needed)
        medical_keywords = {
            "gastric cancer": ["gastric cancer", "stomach tumor", "gastric adenocarcinoma", "gastric malignant tumor"],
            "diagnosis": ["diagnosis", "diagnose", "examination", "detection"],
            "treatment": ["treatment", "chemotherapy", "surgery", "radiotherapy", "targeted therapy", "immunotherapy"],
            "staging": ["staging", "TNM staging", "tumor staging"],
            "screening": ["screening", "early detection", "prevention"],
            "follow-up": ["follow-up", "re-examination", "monitoring"]
        }
        
        # More complex query expansion logic can be added here
        return question
    
    def retrieve_relevant_docs(self, question: str, top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Retrieve relevant documents
        
        Args:
            question: User question
            top_k: Number of documents to return
            
        Returns:
            List of relevant documents
        """
        try:
            # Preprocess question
            processed_question = self.preprocess_question(question)
            
            # Retrieve relevant documents
            results = self.vector_store.search(processed_question, top_k)
            
            # If results are insufficient, try query expansion
            if len(results) < 3:
                # Extract keywords for secondary retrieval
                keywords = self._extract_keywords(question)
                for keyword in keywords[:2]:  # Only try first 2 keywords
                    keyword_results = self.vector_store.search(keyword, top_k=2)
                    results.extend(keyword_results)
                
                # Deduplicate and re-sort
                seen_chunks = set()
                unique_results = []
                for result in results:
                    if result["chunk_id"] not in seen_chunks:
                        seen_chunks.add(result["chunk_id"])
                        unique_results.append(result)
                
                results = sorted(unique_results, key=lambda x: x["score"], reverse=True)
            
            logger.info(f"Retrieved {len(results)} relevant documents")
            return results
            
        except Exception as e:
            logger.error(f"Document retrieval failed: {str(e)}")
            return []
    
    def _extract_keywords(self, question: str) -> List[str]:
        """
        Extract keywords from question
        
        Args:
            question: User question
            
        Returns:
            List of keywords
        """
        # Medical domain keywords
        medical_terms = [
            "gastric cancer", "stomach tumor", "gastric adenocarcinoma", "gastric malignant tumor",
            "diagnosis", "diagnose", "examination", "detection", "pathology",
            "treatment", "chemotherapy", "surgery", "radiotherapy", "targeted therapy", "immunotherapy",
            "staging", "TNM staging", "tumor staging", "T stage", "N stage", "M stage",
            "screening", "early detection", "prevention", "high-risk population",
            "follow-up", "re-examination", "monitoring", "prognosis",
            "symptoms", "signs", "clinical manifestations",
            "imaging", "CT", "MRI", "PET-CT", "gastroscopy",
            "pathology", "histology", "immunohistochemistry",
            "molecular markers", "genetic testing", "biomarkers"
        ]
        
        keywords = []
        question_lower = question.lower()
        
        for term in medical_terms:
            if term in question or term.lower() in question_lower:
                keywords.append(term)
        
        return keywords
    
    def generate_answer(self, question: str, retrieved_docs: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Generate answer
        
        Args:
            question: User question
            retrieved_docs: Retrieved relevant documents
            
        Returns:
            Dictionary containing answer and evidence
        """
        try:
            if not retrieved_docs:
                return {
                    "answer": "Sorry, I couldn't find relevant clinical guideline information to answer your question. Please try using more specific keywords or rephrase your question.",
                    "evidence": [],
                    "confidence": 0.0,
                    "sources": []
                }
            
            # Build evidence text
            evidence_texts = []
            sources = []
            
            for i, doc in enumerate(retrieved_docs[:5]):  # Use at most 5 documents
                evidence_texts.append(f"Evidence {i+1}: {doc['text']}")
                sources.append({
                    "chunk_id": doc["chunk_id"],
                    "file_name": doc["file_name"],
                    "score": doc["score"],
                    "text_preview": doc["text"][:100] + "..." if len(doc["text"]) > 100 else doc["text"]
                })
            
            evidence = "\n\n".join(evidence_texts)
            
            # Build system prompt
            system_prompt = SYSTEM_PROMPT_TEMPLATE

            question_prompt = f"User question: {question}\n Evidence: {evidence}"
            
            # Call LLM to generate answer
            answer = self._call_llm(system_prompt, question_prompt)
            
            # Calculate confidence
            confidence = self._calculate_confidence(retrieved_docs)
            
            return {
                "answer": answer,
                "evidence": retrieved_docs,
                "confidence": confidence,
                "sources": sources,
                "query": question
            }
            
        except Exception as e:
            logger.error(f"Answer generation failed: {str(e)}")
            return {
                "answer": f"Error occurred while generating answer: {str(e)}",
                "evidence": [],
                "confidence": 0.0,
                "sources": []
            }
    
    def _call_llm(self, system_prompt: str, question: str) -> str:
        """
        Call LLM to generate answer
        
        Args:
            system_prompt: System prompt
            question: User question
            
        Returns:
            Generated answer
        """
        try:
            # If OpenAI client is not initialized, use mock LLM
            if self.openai_client is None:
                logger.warning("OpenAI client not initialized, using mock LLM")
                return self._get_mock_answer(question)
            
            # Call OpenAI API
            response = self.openai_client.chat.completions.create(
                model=self.llm_config["model_name"],
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": question}
                ],
                temperature=self.llm_config["temperature"],
                max_completion_tokens=self.llm_config["max_completion_tokens"],
                top_p=self.llm_config["top_p"]
            )
            
            answer = response.choices[0].message.content.strip()
            logger.info("OpenAI API call successful")
            return answer
            
        except Exception as e:
            logger.error(f"OpenAI API call failed: {str(e)}")
            # If API call fails, fallback to mock LLM
            return self._get_mock_answer(question)

    def _get_mock_answer(self, question: str) -> str:
        """
        Get a mock answer (used when OpenAI API is unavailable)
        
        Args:
            question: User question
            
        Returns:
            Mock answer
        """
        return f"""
    Based on the clinical guideline evidence provided, here is my answer to your question: "{question}".

    According to the retrieved guideline content, the clinical management of gastric cancer requires comprehensive consideration of multiple factors. Specific recommendations for diagnosis, treatment, and follow-up should be based on the patient’s individual condition, including tumor stage, pathological type, and overall physical status.

    We recommend that you:
    1. Consult a professional oncologist
    2. Undergo a thorough clinical evaluation
    3. Develop an individualized treatment plan based on the latest clinical guidelines

    Please note that the above information is for reference only. Actual medical decisions must be made by qualified physicians according to the patient’s specific condition.

    ⚠️ Note: You are currently using a mock LLM. To use a real AI model, please configure your OpenAI API key.
    """

    
    def _calculate_confidence(self, retrieved_docs: List[Dict[str, Any]]) -> float:
        """
        Calculate answer confidence
        
        Args:
            retrieved_docs: Retrieved documents
            
        Returns:
            Confidence score (0-1)
        """
        if not retrieved_docs:
            return 0.0
        
        # Calculate confidence based on similarity scores
        scores = [doc["score"] for doc in retrieved_docs]
        avg_score = sum(scores) / len(scores)
        
        # Normalize to 0-1 range
        confidence = min(avg_score, 1.0)
        
        return round(confidence, 3)
    
    def process_question(self, question: str) -> Dict[str, Any]:
        """
        Complete workflow for processing user question
        
        Args:
            question: User question
            
        Returns:
            Complete answer result
        """
        try:
            logger.info(f"Processing question: {question}")
            
            # Retrieve relevant documents
            retrieved_docs = self.retrieve_relevant_docs(question)
            
            # Generate answer
            result = self.generate_answer(question, retrieved_docs)
            
            # Add timestamp
            result["timestamp"] = self._get_timestamp()
            
            logger.info(f"Question processing completed, confidence: {result['confidence']}")
            return result
            
        except Exception as e:
            logger.error(f"Question processing failed: {str(e)}")
            return {
                "answer": f"Error occurred while processing question: {str(e)}",
                "evidence": [],
                "confidence": 0.0,
                "sources": [],
                "query": question,
                "timestamp": self._get_timestamp()
            }
    
    def _get_timestamp(self) -> str:
        """Get current timestamp"""
        from datetime import datetime
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def main():
    """Test function"""
    # Create vector store
    vector_store = VectorStore()
    
    # Create RAG engine
    rag_engine = RAGEngine(vector_store)
    
    # Test questions
    test_questions = [
        "What are the early diagnostic methods for gastric cancer?",
        "What is the TNM staging standard for gastric cancer?",
        "What are the chemotherapy regimens for gastric cancer?",
        "How should gastric cancer patients be followed up after surgery?"
    ]
    
    for question in test_questions:
        print(f"\nQuestion: {question}")
        result = rag_engine.process_question(question)
        print(f"Answer: {result['answer'][:200]}...")
        print(f"Confidence: {result['confidence']}")
        print(f"Evidence count: {len(result['evidence'])}")

if __name__ == "__main__":
    main()
