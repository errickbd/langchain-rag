# 🔍 RAG Pipeline with AWS Bedrock

A complete Retrieval-Augmented Generation (RAG) system built with LangChain and AWS Bedrock, demonstrating document ingestion, semantic search, and context-aware answer generation.

## Overview

This project implements a production-ready RAG pipeline that transforms unstructured documents into a searchable knowledge base. It uses Amazon Titan for embeddings, FAISS for vector storage, and Amazon Nova Lite for answer generation.

## Features

### Document Processing
- **Automatic ingestion** from directory of text files
- **Recursive text splitting** with configurable chunk size (500 chars) and overlap (50 chars)
- **Metadata preservation** for source attribution in answers

### Vector Store
- **FAISS indexing** for fast similarity search
- **Persistence** — save and load indexes to disk
- **Amazon Titan Embeddings** (`amazon.titan-embed-text-v2:0`) for semantic representations

### Semantic Search
- **Similarity search** returning top-k relevant chunks
- **Scored results** with distance metrics for relevance ranking
- **Multi-document retrieval** combining context from multiple sources

### Answer Generation
- **Context injection** into structured prompts
- **Source citation** tracking which documents contributed to answers
- **Graceful handling** when context is insufficient

### RAG System Class
Encapsulates the entire pipeline in a reusable `SimpleRAGPipeline` class:

```python
from rag_pipeline import SimpleRAGPipeline

rag = SimpleRAGPipeline()
rag.load_documents("./documents")
rag.process_documents()
rag.create_index()

result = rag.ask("What are the benefits of solar energy?")
print(result["answer"])
print(result["sources"])
```

## Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                      User Question                           │
└──────────────────────────┬───────────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────────┐
│                    Query Embedding                           │
│               (Amazon Titan Embed v2)                        │
└──────────────────────────┬───────────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────────┐
│                   FAISS Vector Store                         │
│            Similarity Search (top-k chunks)                  │
└──────────────────────────┬───────────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────────┐
│                  Context Assembly                            │
│         Retrieved chunks + source metadata                   │
└──────────────────────────┬───────────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────────┐
│                 Answer Generation                            │
│              (Amazon Nova Lite LLM)                          │
└──────────────────────────┬───────────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────────┐
│              Response + Source Citations                     │
└──────────────────────────────────────────────────────────────┘
```

## Tech Stack

| Component | Technology |
|-----------|------------|
| Embeddings | Amazon Titan Embed Text v2 |
| LLM | Amazon Nova Lite |
| Vector Store | FAISS |
| Framework | LangChain |
| Cloud | AWS Bedrock |

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/rag-pipeline.git
cd rag-pipeline

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install langchain langchain-aws langchain-community faiss-cpu boto3 python-dotenv
```

## Configuration

Create a `.env` file:

```env
AWS_PROFILE=your-aws-profile-name
```

Required AWS permissions:
- `bedrock:InvokeModel` for both embedding and LLM models
- Region: `us-east-1`

## Usage

### Quick Start
```bash
python rag_pipeline.py
```

This runs the complete test suite: document creation, chunking, indexing, search, and answer generation.

### Interactive Mode
Uncomment the last line in `__main__` to enable interactive Q&A:

```python
interactive_rag(vectorstore)
```

### Custom Documents
Replace the sample documents in `rag_docs/` with your own `.txt` files, then rebuild the index:

```python
rag = SimpleRAGPipeline()
rag.load_documents("your_docs_folder")
rag.process_documents()
rag.create_index()
rag.save("my_knowledge_base")
```

## Pipeline Stages

| Stage | Function | Output |
|-------|----------|--------|
| 1. Load | `load_documents()` | List of Document objects |
| 2. Split | `process_documents()` | Chunked documents (500 char) |
| 3. Index | `create_vector_store()` | FAISS index with embeddings |
| 4. Search | `search_documents()` | Top-k relevant chunks |
| 5. Generate | `generate_answer()` | LLM response with context |

## Key Patterns Demonstrated

1. **Document Chunking** — `RecursiveCharacterTextSplitter` with semantic separators (`\n\n`, `\n`, ` `)
2. **Embedding Pipeline** — Batch document embedding with Bedrock
3. **Vector Persistence** — FAISS `save_local` / `load_local` for index reuse
4. **Prompt Engineering** — Context injection with clear instructions for grounded answers
5. **Source Attribution** — Tracking document origins through metadata

## Sample Output

```
❓ Question: What are the benefits of renewable energy?
🔍 Searching for: 'What are the benefits of renewable energy?'
✅ Found 3 relevant chunks

🤖 Answer: Based on the context, renewable energy offers several key benefits:
   reducing greenhouse gas emissions, decreasing dependence on fossil fuels,
   creating jobs in the clean energy sector, and providing long-term energy security.

📚 Sources: renewable_energy.txt, climate_change.txt
```

## License

MIT

---

*Built as part of an AI/DevOps curriculum demonstrating production RAG patterns with AWS Bedrock.*