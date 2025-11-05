"""
Command-line interface for the Employee Onboarding RAG System.
"""

import argparse
import logging
import sys
from typing import Optional
from pathlib import Path

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from vector_store import VectorStoreManager
from rag_system import RAGSystem
from cli.interactive_mode import InteractiveMode

logger = logging.getLogger(__name__)


class CLIInterface:
    """Command-line interface for the RAG system."""
    
    def __init__(self):
        self.vector_store_manager = None
        self.rag_system = None
        self.interactive_mode = None
    
    def setup_logging(self, verbose: bool = False):
        """Setup logging configuration."""
        level = logging.DEBUG if verbose else logging.INFO
        logging.basicConfig(
            level=level,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler('rag_system.log')
            ]
        )
    
    def initialize_system(self, 
                         data_directory: str = "./data",
                         persist_directory: str = "./chroma_db",
                         embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
                         llm_model: str = "gpt-3.5-turbo"):
        """Initialize the RAG system."""
        try:
            logger.info("Initializing RAG system...")
            
            # Initialize vector store manager
            self.vector_store_manager = VectorStoreManager(
                persist_directory=persist_directory,
                collection_name="employee_onboarding",
                embedding_model=embedding_model,
                chunk_size=1000,
                chunk_overlap=200
            )
            
            # Initialize RAG system
            self.rag_system = RAGSystem(
                vector_store_manager=self.vector_store_manager,
                similarity_threshold=0.7,
                model_name=llm_model,
                temperature=0.1,
                max_tokens=1000
            )
            
            # Initialize interactive mode
            self.interactive_mode = InteractiveMode(self.rag_system)
            
            logger.info("RAG system initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error initializing system: {str(e)}")
            return False
    
    def build_knowledge_base(self, data_directory: str, departments: Optional[list] = None):
        """Build the knowledge base from documents."""
        try:
            logger.info(f"Building knowledge base from {data_directory}")
            
            result = self.vector_store_manager.build_knowledge_base(
                data_directory=data_directory,
                departments=departments
            )
            
            if result.get('success'):
                print(f"✅ Knowledge base built successfully!")
                print(f"   - Total chunks: {result['total_chunks']}")
                print(f"   - Departments: {list(result['chunk_stats']['department_distribution'].keys())}")
                return True
            else:
                print(f"❌ Error building knowledge base: {result.get('error', 'Unknown error')}")
                return False
                
        except Exception as e:
            logger.error(f"Error building knowledge base: {str(e)}")
            print(f"❌ Error: {str(e)}")
            return False
    
    def ask_question(self, question: str, 
                    department: Optional[str] = None,
                    show_sources: bool = True,
                    show_follow_ups: bool = True):
        """Ask a question and display the response."""
        try:
            if not self.rag_system:
                print("❌ RAG system not initialized. Please run 'build' command first.")
                return
            
            print(f"\n🤔 Question: {question}")
            print("=" * 80)
            
            # Get response
            response = self.rag_system.ask(
                question=question,
                department=department,
                top_k=5,
                include_sources=show_sources,
                generate_follow_ups=show_follow_ups
            )
            
            # Display answer
            print(f"\n💡 Answer:")
            print(response.answer)
            
            # Display sources
            if show_sources and response.sources:
                print(f"\n📚 Sources:")
                for i, source in enumerate(response.sources, 1):
                    print(f"   {i}. {source['file_name']} (Department: {source['department']})")
                    if source.get('section'):
                        print(f"      Section: {source['section']}")
                    if source.get('contact_emails'):
                        print(f"      Contact: {', '.join(source['contact_emails'])}")
            
            # Display follow-up questions
            if show_follow_ups and response.follow_up_questions:
                print(f"\n❓ Suggested follow-up questions:")
                for i, follow_up in enumerate(response.follow_up_questions, 1):
                    print(f"   {i}. {follow_up}")
            
            # Display quality metrics
            if response.quality_metrics:
                print(f"\n📊 Response Quality:")
                print(f"   - Similarity Score: {response.quality_metrics.get('average_similarity', 'N/A')}")
                print(f"   - Response Length: {response.quality_metrics.get('response_length', 'N/A')} words")
                print(f"   - Has Contact Info: {'Yes' if response.quality_metrics.get('has_contact_info') else 'No'}")
            
        except Exception as e:
            logger.error(f"Error asking question: {str(e)}")
            print(f"❌ Error: {str(e)}")
    
    def show_stats(self):
        """Display system statistics."""
        try:
            if not self.rag_system:
                print("❌ RAG system not initialized.")
                return
            
            stats = self.rag_system.get_system_stats()
            
            print("\n📊 System Statistics")
            print("=" * 50)
            
            # Vector store stats
            if 'vector_store_stats' in stats:
                vs_stats = stats['vector_store_stats']
                print(f"Knowledge Base:")
                print(f"   - Total Chunks: {vs_stats.get('total_chunks', 'N/A')}")
                print(f"   - Collection: {vs_stats.get('collection_name', 'N/A')}")
                
                if 'departments' in vs_stats:
                    print(f"   - Departments: {list(vs_stats['departments'].keys())}")
            
            # Model info
            if 'model_info' in stats:
                model_info = stats['model_info']
                print(f"\nModel Information:")
                print(f"   - LLM Model: {model_info.get('model_name', 'N/A')}")
                print(f"   - Temperature: {model_info.get('temperature', 'N/A')}")
                print(f"   - Max Tokens: {model_info.get('max_tokens', 'N/A')}")
            
            # Retrieval stats
            if 'retrieval_stats' in stats:
                ret_stats = stats['retrieval_stats']
                print(f"\nRetrieval Performance:")
                print(f"   - Average Similarity: {ret_stats.get('average_similarity', 'N/A')}")
                print(f"   - Total Results: {ret_stats.get('total_results', 'N/A')}")
            
        except Exception as e:
            logger.error(f"Error getting stats: {str(e)}")
            print(f"❌ Error: {str(e)}")
    
    def interactive_session(self):
        """Start interactive question-answering session."""
        try:
            if not self.interactive_mode:
                print("❌ Interactive mode not initialized.")
                return
            
            print("\n🎯 Starting Interactive Onboarding Assistant")
            print("Type 'help' for commands, 'quit' to exit")
            print("=" * 60)
            
            self.interactive_mode.start()
            
        except Exception as e:
            logger.error(f"Error in interactive session: {str(e)}")
            print(f"❌ Error: {str(e)}")
    
    def run_command(self, args):
        """Run the appropriate command based on arguments."""
        try:
            # Setup logging
            self.setup_logging(verbose=args.verbose)
            
            # Initialize system
            if not self.initialize_system(
                data_directory=args.data_dir,
                persist_directory=args.persist_dir,
                embedding_model=args.embedding_model,
                llm_model=args.llm_model
            ):
                return 1
            
            # Execute command
            if args.command == 'build':
                return 0 if self.build_knowledge_base(args.data_dir) else 1
            
            elif args.command == 'ask':
                self.ask_question(
                    question=args.question,
                    department=args.department,
                    show_sources=not args.no_sources,
                    show_follow_ups=not args.no_follow_ups
                )
                return 0
            
            elif args.command == 'stats':
                self.show_stats()
                return 0
            
            elif args.command == 'interactive':
                self.interactive_session()
                return 0
            
            else:
                print(f"❌ Unknown command: {args.command}")
                return 1
                
        except Exception as e:
            logger.error(f"Error running command: {str(e)}")
            print(f"❌ Error: {str(e)}")
            return 1


def main():
    """Main entry point for CLI."""
    parser = argparse.ArgumentParser(
        description="Employee Onboarding RAG System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Build knowledge base
  python -m src.cli.cli_interface build --data-dir ./data
  
  # Ask a question
  python -m src.cli.cli_interface ask "What are the safety procedures?"
  
  # Interactive mode
  python -m src.cli.cli_interface interactive
        """
    )
    
    # Global options
    parser.add_argument('--verbose', '-v', action='store_true', help='Enable verbose logging')
    parser.add_argument('--data-dir', default='./data', help='Data directory path')
    parser.add_argument('--persist-dir', default='./chroma_db', help='Vector database directory')
    parser.add_argument('--embedding-model', default='sentence-transformers/all-MiniLM-L6-v2', 
                       help='Embedding model name')
    parser.add_argument('--llm-model', default='gpt-3.5-turbo', help='LLM model name')
    
    # Commands
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Build command
    build_parser = subparsers.add_parser('build', help='Build knowledge base from documents')
    
    # Ask command
    ask_parser = subparsers.add_parser('ask', help='Ask a question')
    ask_parser.add_argument('question', help='Question to ask')
    ask_parser.add_argument('--department', help='Filter by department')
    ask_parser.add_argument('--no-sources', action='store_true', help='Hide sources')
    ask_parser.add_argument('--no-follow-ups', action='store_true', help='Hide follow-up questions')
    
    # Stats command
    stats_parser = subparsers.add_parser('stats', help='Show system statistics')
    
    # Interactive command
    interactive_parser = subparsers.add_parser('interactive', help='Start interactive mode')
    
    # Parse arguments
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return 1
    
    # Run CLI
    cli = CLIInterface()
    return cli.run_command(args)


if __name__ == '__main__':
    sys.exit(main())
