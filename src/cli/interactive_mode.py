"""
Interactive mode for the Employee Onboarding RAG System.
Provides a conversational interface for asking questions.
"""

import logging
from typing import List, Dict, Any, Optional
import re

logger = logging.getLogger(__name__)


class InteractiveMode:
    """Interactive question-answering mode."""
    
    def __init__(self, rag_system):
        """
        Initialize interactive mode.
        
        Args:
            rag_system: RAGSystem instance
        """
        self.rag_system = rag_system
        self.conversation_history = []
        self.current_department = None
        self.current_topic = None
        
        # Common commands
        self.commands = {
            'help': self._show_help,
            'clear': self._clear_history,
            'stats': self._show_stats,
            'departments': self._list_departments,
            'department': self._set_department,
            'topic': self._set_topic,
            'history': self._show_history,
            'quit': self._quit,
            'exit': self._quit
        }
        
        # Welcome message
        self.welcome_message = """
🎉 Welcome to ChemCorp Employee Onboarding Assistant! 🎉

I'm here to help you with questions about:
• Company policies and procedures
• Safety guidelines and requirements
• HR information and benefits
• IT systems and software
• Process operations and quality standards
• Security policies and compliance

Type 'help' to see available commands, or just ask me a question!
        """
    
    def start(self):
        """Start the interactive session."""
        print(self.welcome_message)
        
        while True:
            try:
                # Get user input
                user_input = input("\n💬 You: ").strip()
                
                if not user_input:
                    continue
                
                # Check for commands
                if user_input.startswith('/'):
                    command = user_input[1:].lower()
                    if command in self.commands:
                        self.commands[command]()
                        continue
                    else:
                        print("❌ Unknown command. Type 'help' for available commands.")
                        continue
                
                # Process question
                self._process_question(user_input)
                
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye! Have a great day at ChemCorp!")
                break
            except Exception as e:
                logger.error(f"Error in interactive mode: {str(e)}")
                print(f"❌ An error occurred: {str(e)}")
    
    def _process_question(self, question: str):
        """Process a user question."""
        try:
            # Add to conversation history
            self.conversation_history.append({
                'question': question,
                'department': self.current_department,
                'topic': self.current_topic
            })
            
            # Get response from RAG system
            response = self.rag_system.ask(
                question=question,
                department=self.current_department,
                top_k=5,
                include_sources=True,
                generate_follow_ups=True
            )
            
            # Display response
            self._display_response(response)
            
            # Update current topic based on response
            self._update_topic_from_response(response)
            
        except Exception as e:
            logger.error(f"Error processing question: {str(e)}")
            print(f"❌ Error processing your question: {str(e)}")
    
    def _display_response(self, response):
        """Display the RAG response in a formatted way."""
        print(f"\n🤖 Assistant: {response.answer}")
        
        # Show sources if available
        if response.sources:
            print(f"\n📚 Sources:")
            for i, source in enumerate(response.sources[:3], 1):  # Show top 3 sources
                print(f"   {i}. {source['file_name']} ({source['department']})")
                if source.get('section'):
                    print(f"      └─ {source['section']}")
        
        # Show follow-up questions
        if response.follow_up_questions:
            print(f"\n❓ You might also ask:")
            for i, follow_up in enumerate(response.follow_up_questions[:2], 1):  # Show top 2
                print(f"   {i}. {follow_up}")
        
        # Show quality indicator
        if response.quality_metrics:
            similarity = response.quality_metrics.get('average_similarity', 0)
            if similarity > 0.8:
                print("   ✅ High confidence response")
            elif similarity > 0.6:
                print("   ⚠️  Medium confidence response")
            else:
                print("   ❓ Low confidence response - please verify information")
    
    def _update_topic_from_response(self, response):
        """Update current topic based on response content."""
        # Simple topic extraction based on department
        if response.sources:
            departments = [source['department'] for source in response.sources]
            if departments:
                self.current_topic = departments[0].lower()
    
    def _show_help(self):
        """Show help information."""
        help_text = """
🔧 Available Commands:
   /help          - Show this help message
   /clear         - Clear conversation history
   /stats         - Show system statistics
   /departments   - List available departments
   /department    - Set current department filter
   /topic         - Set current topic
   /history       - Show conversation history
   /quit, /exit   - Exit the program

💡 Tips:
   • Ask specific questions for better answers
   • Use department names to narrow down results
   • Try follow-up questions for more details
   • Use keywords related to your question

📞 Need help? Contact HR at hr@chemcorp.com or ext. 2000
        """
        print(help_text)
    
    def _clear_history(self):
        """Clear conversation history."""
        self.conversation_history = []
        self.current_department = None
        self.current_topic = None
        print("✅ Conversation history cleared")
    
    def _show_stats(self):
        """Show system statistics."""
        try:
            stats = self.rag_system.get_system_stats()
            
            print("\n📊 System Statistics:")
            print("=" * 40)
            
            if 'vector_store_stats' in stats:
                vs_stats = stats['vector_store_stats']
                print(f"Knowledge Base: {vs_stats.get('total_chunks', 'N/A')} chunks")
                
                if 'departments' in vs_stats:
                    dept_count = len(vs_stats['departments'])
                    print(f"Departments: {dept_count} available")
            
            if 'model_info' in stats:
                model_info = stats['model_info']
                print(f"Model: {model_info.get('model_name', 'N/A')}")
            
            print(f"Conversation: {len(self.conversation_history)} questions asked")
            
        except Exception as e:
            print(f"❌ Error getting stats: {str(e)}")
    
    def _list_departments(self):
        """List available departments."""
        try:
            stats = self.rag_system.get_system_stats()
            
            if 'vector_store_stats' in stats and 'departments' in stats['vector_store_stats']:
                departments = stats['vector_store_stats']['departments']
                print("\n🏢 Available Departments:")
                print("=" * 30)
                
                for dept, count in departments.items():
                    print(f"   {dept}: {count} chunks")
            else:
                print("❌ No department information available")
                
        except Exception as e:
            print(f"❌ Error listing departments: {str(e)}")
    
    def _set_department(self):
        """Set current department filter."""
        dept = input("Enter department name (or 'none' to clear): ").strip()
        
        if dept.lower() in ['none', 'clear', '']:
            self.current_department = None
            print("✅ Department filter cleared")
        else:
            self.current_department = dept.upper()
            print(f"✅ Department filter set to: {self.current_department}")
    
    def _set_topic(self):
        """Set current topic."""
        topic = input("Enter topic: ").strip()
        
        if topic:
            self.current_topic = topic.lower()
            print(f"✅ Topic set to: {self.current_topic}")
        else:
            print("❌ Please enter a valid topic")
    
    def _show_history(self):
        """Show conversation history."""
        if not self.conversation_history:
            print("📝 No conversation history")
            return
        
        print("\n📝 Conversation History:")
        print("=" * 40)
        
        for i, entry in enumerate(self.conversation_history[-10:], 1):  # Show last 10
            dept_info = f" [{entry['department']}]" if entry['department'] else ""
            print(f"   {i}. {entry['question']}{dept_info}")
    
    def _quit(self):
        """Quit the program."""
        print("\n👋 Thank you for using ChemCorp Employee Onboarding Assistant!")
        print("   Have a great day and welcome to the team! 🎉")
        exit(0)
    
    def _get_suggested_questions(self) -> List[str]:
        """Get suggested questions based on current context."""
        suggestions = [
            "What are the company's core values?",
            "How do I access my employee benefits?",
            "What safety procedures do I need to know?",
            "How do I get IT support?",
            "What is the company's vacation policy?",
            "How do I report a safety incident?",
            "What training do I need to complete?",
            "How do I access the employee portal?",
            "What are the working hours?",
            "Who should I contact for HR questions?"
        ]
        
        # Filter by current department if set
        if self.current_department:
            dept_suggestions = {
                'HR': [
                    "What are my benefits?",
                    "How do I access the employee portal?",
                    "What is the vacation policy?",
                    "Who is my HR contact?"
                ],
                'SAFETY': [
                    "What safety procedures do I need to follow?",
                    "How do I report a safety incident?",
                    "What PPE do I need?",
                    "What are the emergency procedures?"
                ],
                'IT': [
                    "How do I get IT support?",
                    "What software do I have access to?",
                    "How do I reset my password?",
                    "What is the VPN policy?"
                ],
                'PROCESS': [
                    "What training do I need for this process?",
                    "What are the quality standards?",
                    "How do I operate this equipment?",
                    "What are the safety considerations?"
                ]
            }
            
            if self.current_department in dept_suggestions:
                suggestions = dept_suggestions[self.current_department]
        
        return suggestions[:5]  # Return top 5 suggestions
