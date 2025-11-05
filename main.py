#!/usr/bin/env python3
"""
Main entry point for the Employee Onboarding RAG System.
"""

import sys
import os
from pathlib import Path

# Add src to Python path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from cli.cli_interface import main

if __name__ == "__main__":
    sys.exit(main())
