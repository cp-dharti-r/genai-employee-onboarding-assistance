#!/usr/bin/env python3
"""
Quick start example for the Employee Onboarding RAG System.
This script demonstrates the basic usage of the system.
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


def main():
    """Main function demonstrating basic RAG system usage."""
    print("🚀 Employee Onboarding RAG System - Quick Start")
    print("=" * 60)
    
    try:
        # Step 1: Initialize Vector Store Manager
        print("\n📚 Step 1: Initializing Vector Store Manager...")
        vector_store_manager = VectorStoreManager(
            persist_directory="./chroma_db",
            collection_name="employee_onboarding",
            embedding_model="sentence-transformers/all-MiniLM-L6-v2",
            chunk_size=1000,
            chunk_overlap=200
        )
        print("✅ Vector Store Manager initialized")
        
        # Step 2: Build Knowledge Base
        print("\n🏗️  Step 2: Building Knowledge Base...")
        if not Path("./data").exists():
            print("❌ Data directory not found. Please ensure './data' directory exists.")
            return
        
        result = vector_store_manager.build_knowledge_base("./data")
        
        if result.get('success'):
            print(f"✅ Knowledge base built successfully!")
            print(f"   - Total chunks: {result['total_chunks']}")
            print(f"   - Departments: {list(result['chunk_stats']['department_distribution'].keys())}")
        else:
            print(f"❌ Failed to build knowledge base: {result.get('error')}")
            return
        
        # Step 3: Initialize RAG System
        print("\n🤖 Step 3: Initializing RAG System...")
        rag_system = RAGSystem(
            vector_store_manager=vector_store_manager,
            similarity_threshold=0.7,
            model_name="gpt-3.5-turbo",
            temperature=0.1,
            max_tokens=1000
        )
        print("✅ RAG System initialized")
        
        # Step 4: Ask Questions
        print("\n💬 Step 4: Asking Questions...")
        
        questions = [
            "What are the company's core values?",
            "What safety procedures do I need to know?",
            "How do I access my employee benefits?",
            "What IT systems are available?",
            "What are the working hours?"
        ]
        
        for i, question in enumerate(questions, 1):
            print(f"\n{i}. Question: {question}")
            print("-" * 50)
            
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
        
        # Step 5: Show System Statistics
        print("\n📊 Step 5: System Statistics...")
        stats = rag_system.get_system_stats()
        
        if 'vector_store_stats' in stats:
            vs_stats = stats['vector_store_stats']
            print(f"Total chunks: {vs_stats.get('total_chunks', 'N/A')}")
            print(f"Departments: {list(vs_stats.get('departments', {}).keys())}")
        
        if 'model_info' in stats:
            model_info = stats['model_info']
            print(f"LLM Model: {model_info.get('model_name', 'N/A')}")
        
        print("\n🎉 Quick start completed successfully!")
        print("\nNext steps:")
        print("1. Try the interactive mode: python main.py interactive")
        print("2. Ask specific questions: python main.py ask 'Your question here'")
        print("3. Check the README.md for more advanced features")
        
    except Exception as e:
        logger.error(f"Quick start failed: {str(e)}")
        print(f"❌ Quick start failed: {str(e)}")
        print("\nTroubleshooting:")
        print("1. Ensure you have installed all dependencies: pip install -r requirements.txt")
        print("2. Check that the data directory exists with company documents")
        print("3. Verify your OpenAI API key is set in the environment")


if __name__ == "__main__":
    main()
