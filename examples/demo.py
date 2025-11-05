#!/usr/bin/env python3
"""
Demo script for the Employee Onboarding RAG System.
Shows how to use the system programmatically.
"""

import sys
import os
from pathlib import Path

# Add src to Python path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from vector_store import VectorStoreManager
from rag_system import RAGSystem
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def demo_basic_usage():
    """Demonstrate basic usage of the RAG system."""
    print("🚀 Employee Onboarding RAG System Demo")
    print("=" * 50)
    
    try:
        # Initialize vector store manager
        print("📚 Initializing vector store manager...")
        vector_store_manager = VectorStoreManager(
            persist_directory="./chroma_db",
            collection_name="employee_onboarding",
            embedding_model="sentence-transformers/all-MiniLM-L6-v2",
            chunk_size=1000,
            chunk_overlap=200
        )
        
        # Build knowledge base
        print("🏗️  Building knowledge base...")
        result = vector_store_manager.build_knowledge_base("./data")
        
        if not result.get('success'):
            print(f"❌ Failed to build knowledge base: {result.get('error')}")
            return
        
        print(f"✅ Knowledge base built with {result['total_chunks']} chunks")
        
        # Initialize RAG system
        print("🤖 Initializing RAG system...")
        rag_system = RAGSystem(
            vector_store_manager=vector_store_manager,
            similarity_threshold=0.7,
            model_name="gpt-3.5-turbo",
            temperature=0.1,
            max_tokens=1000
        )
        
        # Demo questions
        demo_questions = [
            "What are the company's core values?",
            "What safety procedures do I need to know?",
            "How do I access my employee benefits?",
            "What IT systems are available?",
            "What are the working hours?"
        ]
        
        print("\n💬 Demo Questions and Answers:")
        print("=" * 50)
        
        for i, question in enumerate(demo_questions, 1):
            print(f"\n{i}. Question: {question}")
            print("-" * 30)
            
            # Get response
            response = rag_system.ask(question, top_k=3)
            
            # Display answer
            print(f"Answer: {response.answer}")
            
            # Display sources
            if response.sources:
                print(f"Sources: {len(response.sources)} documents")
                for source in response.sources[:2]:  # Show top 2 sources
                    print(f"  - {source['file_name']} ({source['department']})")
            
            # Display follow-up questions
            if response.follow_up_questions:
                print(f"Follow-up: {response.follow_up_questions[0]}")
            
            print()
        
        # Show system stats
        print("📊 System Statistics:")
        print("=" * 30)
        stats = rag_system.get_system_stats()
        
        if 'vector_store_stats' in stats:
            vs_stats = stats['vector_store_stats']
            print(f"Total chunks: {vs_stats.get('total_chunks', 'N/A')}")
            print(f"Departments: {list(vs_stats.get('departments', {}).keys())}")
        
        print("\n✅ Demo completed successfully!")
        
    except Exception as e:
        logger.error(f"Demo failed: {str(e)}")
        print(f"❌ Demo failed: {str(e)}")


def demo_department_specific():
    """Demonstrate department-specific queries."""
    print("\n🏢 Department-Specific Demo")
    print("=" * 40)
    
    try:
        # Initialize system (assuming knowledge base is already built)
        vector_store_manager = VectorStoreManager(
            persist_directory="./chroma_db",
            collection_name="employee_onboarding"
        )
        
        rag_system = RAGSystem(vector_store_manager)
        
        # Department-specific questions
        dept_questions = {
            "HR": "What are the vacation policies?",
            "SAFETY": "What PPE do I need to wear?",
            "IT": "How do I get software access?",
            "PROCESS": "What are the quality standards?"
        }
        
        for dept, question in dept_questions.items():
            print(f"\n{dept} Department:")
            print(f"Question: {question}")
            
            response = rag_system.ask(question, department=dept, top_k=3)
            print(f"Answer: {response.answer[:200]}...")
            print()
        
    except Exception as e:
        logger.error(f"Department demo failed: {str(e)}")
        print(f"❌ Department demo failed: {str(e)}")


def demo_keyword_search():
    """Demonstrate keyword-based search."""
    print("\n🔍 Keyword Search Demo")
    print("=" * 30)
    
    try:
        # Initialize system
        vector_store_manager = VectorStoreManager(
            persist_directory="./chroma_db",
            collection_name="employee_onboarding"
        )
        
        rag_system = RAGSystem(vector_store_manager)
        
        # Keyword-based searches
        keyword_searches = [
            ("safety training", ["safety", "training", "procedures"]),
            ("employee benefits", ["benefits", "insurance", "vacation"]),
            ("IT support", ["IT", "software", "technical", "support"])
        ]
        
        for question, keywords in keyword_searches:
            print(f"\nQuestion: {question}")
            print(f"Keywords: {', '.join(keywords)}")
            
            response = rag_system.ask_with_keywords(
                question=question,
                keywords=keywords,
                top_k=3
            )
            
            print(f"Answer: {response.answer[:200]}...")
            print()
        
    except Exception as e:
        logger.error(f"Keyword demo failed: {str(e)}")
        print(f"❌ Keyword demo failed: {str(e)}")


if __name__ == "__main__":
    print("🎯 Employee Onboarding RAG System - Demo Script")
    print("=" * 60)
    
    # Check if data directory exists
    if not Path("./data").exists():
        print("❌ Data directory not found. Please ensure './data' directory exists with company documents.")
        sys.exit(1)
    
    # Run demos
    demo_basic_usage()
    demo_department_specific()
    demo_keyword_search()
    
    print("\n🎉 All demos completed!")
    print("Try running the interactive mode: python main.py interactive")
