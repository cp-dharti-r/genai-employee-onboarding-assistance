"""
Setup script for the Employee Onboarding RAG System.
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read the README file
this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text()

# Read requirements
requirements = []
with open("requirements.txt", "r") as f:
    requirements = [line.strip() for line in f if line.strip() and not line.startswith("#")]

setup(
    name="employee-onboarding-rag",
    version="1.0.0",
    author="AI Assistant",
    author_email="ai@chemcorp.com",
    description="A comprehensive RAG system for employee onboarding at ChemCorp Industries",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/chemcorp/employee-onboarding-rag",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: End Users/Desktop",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Office/Business :: Human Resources",
        "Topic :: Text Processing :: Linguistic",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.4.3",
            "pytest-cov>=4.1.0",
            "black>=23.11.0",
            "flake8>=6.1.0",
            "mypy>=1.7.0",
        ],
        "docs": [
            "sphinx>=7.1.0",
            "sphinx-rtd-theme>=1.3.0",
            "myst-parser>=2.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "employee-rag=cli.cli_interface:main",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["*.md", "*.txt", "*.yml", "*.yaml"],
    },
    keywords=[
        "rag",
        "retrieval-augmented-generation",
        "employee-onboarding",
        "vector-database",
        "chromadb",
        "openai",
        "langchain",
        "nlp",
        "ai",
        "hr",
        "knowledge-base",
    ],
    project_urls={
        "Bug Reports": "https://github.com/chemcorp/employee-onboarding-rag/issues",
        "Source": "https://github.com/chemcorp/employee-onboarding-rag",
        "Documentation": "https://employee-onboarding-rag.readthedocs.io/",
    },
)
