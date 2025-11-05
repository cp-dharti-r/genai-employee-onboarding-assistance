#!/bin/bash
# Demo script for Employee Onboarding RAG System

set -e

echo "🎯 Employee Onboarding RAG System - Demo"
echo "========================================"

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "❌ Virtual environment not found. Please run install.sh first."
    exit 1
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source venv/bin/activate

# Check if .env file exists
if [ ! -f ".env" ]; then
    echo "❌ .env file not found. Please run install.sh first."
    exit 1
fi

# Check if data directory exists
if [ ! -d "data" ]; then
    echo "❌ Data directory not found. Please ensure data/ directory exists with company documents."
    exit 1
fi

# Check if knowledge base exists
if [ ! -d "chroma_db" ] || [ -z "$(ls -A chroma_db 2>/dev/null)" ]; then
    echo "🏗️  Building knowledge base..."
    python main.py build --data-dir ./data
else
    echo "✅ Knowledge base already exists"
fi

echo ""
echo "🚀 Starting demo..."
echo ""

# Run the demo
python examples/demo.py

echo ""
echo "🎉 Demo completed!"
echo ""
echo "Try these commands:"
echo "  python main.py interactive    # Interactive mode"
echo "  python main.py ask 'Your question here'  # Ask a question"
echo "  python main.py stats          # Show system statistics"
