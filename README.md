# Employee Onboarding RAG System

A comprehensive RAG (Retrieval-Augmented Generation) system for employee onboarding at ChemCorp Industries, a chemical manufacturing company. This system provides instant answers to employee questions by leveraging vector databases and large language models.

## 🎯 Features

- **Document Processing**: Automatic processing of various document formats (PDF, Markdown, DOCX, HTML, TXT)
- **Vector Database**: ChromaDB-based storage with semantic search capabilities
- **RAG Pipeline**: Complete retrieval-augmented generation system
- **Interactive CLI**: User-friendly command-line interface
- **Department-Specific Queries**: Filter responses by department (HR, Safety, IT, Process, etc.)
- **Comprehensive Testing**: Unit tests and evaluation capabilities
- **Extensible Architecture**: Modular design for easy customization

## 🏗️ Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Documents     │───▶│ Document         │───▶│ Vector Database │
│   (PDF, MD,     │    │ Processor        │    │ (ChromaDB)      │
│    DOCX, etc.)  │    │                  │    │                 │
└─────────────────┘    └──────────────────┘    └─────────────────┘
                                                         │
┌─────────────────┐    ┌──────────────────┐             │
│   User Query    │───▶│   RAG System     │◀────────────┘
│                 │    │                  │
└─────────────────┘    └──────────────────┘
                                │
                       ┌──────────────────┐
                       │   LLM Response   │
                       │   (OpenAI GPT)   │
                       └──────────────────┘
```

## 📁 Project Structure

```
genai-employee-onboarding-assistance/
├── src/
│   ├── document_processor/     # Document loading and chunking
│   │   ├── document_loader.py
│   │   ├── text_splitter.py
│   │   └── document_processor.py
│   ├── vector_store/           # Vector database operations
│   │   ├── embedding_generator.py
│   │   ├── vector_database.py
│   │   └── vector_store_manager.py
│   ├── rag_system/            # RAG pipeline
│   │   ├── retriever.py
│   │   ├── generator.py
│   │   └── rag_system.py
│   └── cli/                   # Command-line interface
│       ├── cli_interface.py
│       └── interactive_mode.py
├── data/                      # Sample company documents
│   ├── hr/                   # HR policies and procedures
│   ├── process/              # Process operations
│   ├── software/             # IT systems and software
│   ├── security/             # Security policies
│   ├── safety/               # Safety procedures
│   └── quality/              # Quality standards
├── examples/                  # Example scripts
├── tests/                     # Unit tests
├── main.py                   # Main entry point
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
git clone <repository-url>
cd genai-employee-onboarding-assistance

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
cp .env.example .env
# Edit .env with your OpenAI API key
```

### 2. Build Knowledge Base

```bash
# Build the knowledge base from documents
python main.py build --data-dir ./data
```

### 3. Ask Questions

```bash
# Ask a single question
python main.py ask "What are the safety procedures?"

# Ask with department filter
python main.py ask "What are the vacation policies?" --department HR

# Start interactive mode
python main.py interactive
```

## 💻 Usage Examples

### Command Line Interface

```bash
# Build knowledge base
python main.py build

# Ask questions
python main.py ask "How do I access my employee benefits?"
python main.py ask "What safety equipment do I need?" --department SAFETY

# Show system statistics
python main.py stats

# Interactive mode
python main.py interactive
```

### Programmatic Usage

```python
from src.vector_store import VectorStoreManager
from src.rag_system import RAGSystem

# Initialize system
vector_store_manager = VectorStoreManager(
    persist_directory="./chroma_db",
    embedding_model="sentence-transformers/all-MiniLM-L6-v2"
)

# Build knowledge base
vector_store_manager.build_knowledge_base("./data")

# Initialize RAG system
rag_system = RAGSystem(vector_store_manager)

# Ask questions
response = rag_system.ask("What are the company's core values?")
print(response.answer)
```

### Interactive Mode

The interactive mode provides a conversational interface:

```
🎉 Welcome to ChemCorp Employee Onboarding Assistant! 🎉

💬 You: What are the safety procedures?
🤖 Assistant: Based on our safety policies, all employees must follow these key procedures...

📚 Sources:
   1. safety_procedures.md (SAFETY)
      └─ Personal Protective Equipment
   2. employee_handbook.md (HR)

❓ You might also ask:
   1. What PPE do I need to wear?
   2. How do I report a safety incident?

💬 You: /help
🔧 Available Commands:
   /help          - Show help message
   /clear         - Clear conversation history
   /stats         - Show system statistics
   /departments   - List available departments
   /department    - Set department filter
   /quit          - Exit the program
```

## 🔧 Configuration

### Environment Variables

Create a `.env` file with the following variables:

```env
# OpenAI API Key (required for LLM functionality)
OPENAI_API_KEY=your_openai_api_key_here

# Optional: Hugging Face API Key for alternative models
HUGGINGFACE_API_KEY=your_huggingface_api_key_here

# Vector Database Configuration
CHROMA_PERSIST_DIRECTORY=./chroma_db

# Model Configuration
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
LLM_MODEL=gpt-3.5-turbo
```

### Model Configuration

The system supports various embedding models and LLMs:

**Embedding Models:**
- `sentence-transformers/all-MiniLM-L6-v2` (default)
- `sentence-transformers/all-mpnet-base-v2`
- `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`

**LLM Models:**
- `gpt-3.5-turbo` (default)
- `gpt-4`
- `text-davinci-003`

## 📊 Sample Data

The system includes comprehensive sample data for ChemCorp Industries:

### HR Department
- Employee handbook with policies and procedures
- Onboarding checklist and requirements
- Benefits and compensation information
- Contact information and resources

### Process Department
- Chemical process operations
- Safety procedures and protocols
- Quality control standards
- Environmental compliance requirements

### IT Department
- Software systems and applications
- IT security policies
- Network and infrastructure information
- Support and troubleshooting guides

### Security Department
- Physical security procedures
- Information security policies
- Chemical security protocols
- Emergency response procedures

### Safety Department
- Personal protective equipment requirements
- Safety training procedures
- Incident reporting protocols
- Emergency response guidelines

### Quality Department
- Quality management system
- ISO 9001 compliance procedures
- Testing and inspection protocols
- Continuous improvement processes

## 🧪 Testing

Run the test suite:

```bash
# Run all tests
python -m pytest tests/

# Run specific test modules
python -m pytest tests/test_document_processor.py
python -m pytest tests/test_rag_system.py

# Run with coverage
python -m pytest tests/ --cov=src/
```

### Demo Script

Run the demo script to see the system in action:

```bash
python examples/demo.py
```

## 🔍 Advanced Features

### Department-Specific Queries

Filter responses by department:

```python
# HR-specific questions
response = rag_system.ask("What are my benefits?", department="HR")

# Safety-specific questions
response = rag_system.ask("What PPE do I need?", department="SAFETY")
```

### Keyword-Based Search

Use specific keywords for better retrieval:

```python
response = rag_system.ask_with_keywords(
    question="Tell me about safety training",
    keywords=["safety", "training", "procedures", "PPE"]
)
```

### Response Quality Evaluation

Evaluate response quality:

```python
response = rag_system.ask("What are the safety procedures?")
quality = rag_system.evaluate_response_quality(response)
print(f"Quality Score: {quality['overall_quality_score']}")
```

### Batch Processing

Process multiple questions at once:

```python
questions = [
    "What are the vacation policies?",
    "What safety equipment do I need?",
    "How do I access IT support?"
]
responses = rag_system.batch_ask(questions)
```

## 🔬 Technical Implementation Details

### Document Splitting Techniques

The system implements multiple document splitting strategies for optimal vector storage:

#### 1. **Paragraph-Based Splitting** (Primary Method)
- Splits documents by paragraph boundaries (double line breaks)
- Maintains semantic coherence within chunks
- Respects configurable chunk size limits
- Automatically handles overlap between chunks

#### 2. **Character-Based Splitting** (Fallback Method)
- Fixed-size chunking with configurable overlap
- Sentence boundary adjustment for better context
- Word boundary preservation
- Prevents splitting in the middle of words

#### 3. **Overlap Strategy**
- Configurable chunk overlap (default: 200 characters)
- Prevents information loss at chunk boundaries
- Word-boundary aware overlap extraction
- Ensures context continuity between chunks

#### 4. **Metadata Extraction**
- **Headers**: Extracts Markdown headers (H1-H6) for section identification
- **Lists**: Detects list items for structured content
- **Code Blocks**: Identifies code blocks for technical documentation
- **Contact Information**: Extracts emails and phone numbers automatically

#### 5. **Post-Processing**
- Filters very short chunks (< 50 characters)
- Removes whitespace-heavy chunks
- Normalizes sentence endings
- Cleans and standardizes content

**Configuration**:
```python
# Customize splitting parameters
CHUNK_SIZE = 1000        # Maximum characters per chunk
CHUNK_OVERLAP = 200      # Overlap between chunks
```

### RAG Techniques Implemented

The system employs multiple RAG (Retrieval-Augmented Generation) techniques to provide accurate, context-aware responses:

#### 1. **Semantic Search**
- Vector similarity search using embeddings
- Cosine similarity calculation
- Configurable similarity threshold filtering
- Top-k retrieval with ranking

#### 2. **Hybrid Retrieval**
- Combines semantic search with keyword matching
- Keyword-based score boosting
- Word overlap scoring
- Multiple retrieval strategies

#### 3. **Reranking**
- Multi-factor scoring system:
  - **Vector Similarity** (60%): Primary embedding-based similarity
  - **Word Overlap** (20%): Direct keyword matches
  - **Title Relevance** (up to 20%): Header/section relevance boost
  - **Department Relevance** (10%): Department-specific weighting
  - **Contact Information** (10%): Boost for chunks with contact details
- Sorts results by composite score

#### 4. **Context Preparation**
- Aggregates multiple retrieved documents
- Includes metadata (department, source file, section headers)
- Maintains document attribution
- Optimizes context length for LLM

#### 5. **Prompt Engineering**
- **System Prompts**: Role definition and guidelines
- **Context-Aware Templates**: Dynamic prompt construction
- **Source Attribution**: Automatic inclusion of source information
- **Fallback Handling**: Graceful handling of missing context

#### 6. **Response Generation**
- LLM-based generation using OpenAI GPT models
- Temperature control for response consistency
- Token limit management
- Quality metrics calculation

#### 7. **Advanced RAG Features**
- **Department Filtering**: Filter retrieval by department
- **File Filtering**: Search within specific documents
- **Follow-up Questions**: Automatic generation of related questions
- **Batch Processing**: Handle multiple questions efficiently
- **Quality Evaluation**: Response quality metrics

**Configuration**:
```python
# RAG system parameters
SIMILARITY_THRESHOLD = 0.7    # Minimum similarity for retrieval
MAX_CHUNKS_PER_QUERY = 5      # Maximum context chunks
TEMPERATURE = 0.1              # LLM temperature (lower = more consistent)
MAX_TOKENS = 1000              # Maximum response length
```

### Vector Database Implementation

#### Storage Strategy
- **ChromaDB**: Persistent vector database with local storage
- **Embedding Models**: Multiple model support (Sentence Transformers, OpenAI, HuggingFace)
- **Metadata Storage**: Rich metadata for each chunk (department, source, index, etc.)
- **Collection Management**: Organized collections with descriptions

#### Query Operations
- Semantic similarity search
- Metadata-based filtering
- Department and file-level queries
- Batch retrieval operations

## 📈 Performance Metrics

The system provides various performance metrics:

- **Retrieval Performance**: Similarity scores, result counts
- **Response Quality**: Length, relevance, completeness
- **System Statistics**: Chunk counts, department distribution
- **Model Performance**: Token usage, response time

## 🛠️ Customization

### Adding New Document Types

Extend the `DocumentLoader` class to support new formats:

```python
class CustomDocumentLoader(DocumentLoader):
    def _load_custom_format(self, file_path):
        # Implement custom format loading
        pass
```

### Custom Embedding Models

Use different embedding models:

```python
vector_store_manager = VectorStoreManager(
    embedding_model="sentence-transformers/all-mpnet-base-v2",
    embedding_provider="sentence_transformers"
)
```

### Custom LLM Models

Configure different LLM models:

```python
rag_system = RAGSystem(
    vector_store_manager=vector_store_manager,
    model_name="gpt-4",
    temperature=0.2,
    max_tokens=1500
)
```

## 📋 Requirements & Implementation Status

This project implements a comprehensive RAG system for employee onboarding. See **[REQUIREMENTS_REVIEW.md](REQUIREMENTS_REVIEW.md)** for a detailed analysis of:

- ✅ Complete requirements coverage (95%)
- ✅ All implemented splitting techniques
- ✅ All implemented RAG techniques
- ✅ Vector database operations
- 🔍 Potential improvements and enhancements

### Quick Status Summary

| Requirement | Status |
|------------|--------|
| Collect company information from departments | ✅ Complete |
| Store data in vector database | ✅ Complete |
| Document splitting techniques | ✅ Complete (Multiple strategies) |
| RAG system for instant answers | ✅ Complete (Full pipeline) |
| VectorDB queries | ✅ Complete (Semantic + Hybrid) |
| Context provision to LLM | ✅ Complete (Advanced prompt engineering) |

## 🚀 Future Enhancements

### Potential Improvements

The system is production-ready and meets all requirements. Potential enhancements include:

1. **Advanced Splitting**:
   - Semantic chunking using embeddings
   - Recursive character splitting
   - Markdown/HTML-aware structure preservation
   - Table-aware splitting

2. **Enhanced RAG**:
   - Query expansion with synonyms
   - Multi-hop retrieval for complex questions
   - BM25 keyword search integration
   - Cross-encoder reranking

3. **Evaluation Framework**:
   - Comprehensive RAG quality metrics
   - Benchmarking with standard datasets
   - Hallucination detection

4. **Additional Features**:
   - Web interface
   - Multi-language support
   - Real-time document updates

See [REQUIREMENTS_REVIEW.md](REQUIREMENTS_REVIEW.md) for detailed recommendations.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [LangChain](https://github.com/langchain-ai/langchain) for RAG framework
- [ChromaDB](https://github.com/chroma-core/chroma) for vector database
- [Sentence Transformers](https://github.com/UKPLab/sentence-transformers) for embeddings
- [OpenAI](https://openai.com/) for language models

## 📞 Support

For questions and support:
- Create an issue in the repository
- Contact the development team
- Check the documentation and examples

---

**Built with ❤️ for ChemCorp Industries Employee Onboarding**