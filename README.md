# Production-Grade RAG System

A production-ready **Retrieval Augmented Generation (RAG)** system built for
an ML Engineer portfolio. It demonstrates end-to-end ML engineering skills:
document ingestion, embedding pipelines, vector search, LLM integration,
REST API development, evaluation, monitoring, and Docker deployment.

---

## Architecture

```
Documents (PDF/DOCX/HTML)
        │
        ▼
┌──────────────────┐    ┌────────────────────┐
│ Ingestion        │    │ FastAPI             │◄── User Query
│ load/clean/chunk │    │ /upload /query      │
└────────┬─────────┘    └────────┬───────────┘
         │                       │
         ▼                       ▼
┌──────────────────────────────────────────┐
│         Embedding Pipeline               │
│      SentenceTransformers (MiniLM)       │
└──────────────┬───────────────────────────┘
               │
       ┌───────▼────────┐   ┌────────────────┐
       │  Vector Store  │──►│  Retriever     │
       │  FAISS/Chroma  │   │  top-k search  │
       └────────────────┘   └───────┬────────┘
                                    │
                            ┌───────▼────────┐
                            │  LLM Generator │
                            │  OpenAI/Ollama │
                            └───────┬────────┘
                                    │
                             Structured Answer
                          (with sources + metrics)
```

---

## Quick Start

### 1. Clone and set up environment

```bash
git clone https://github.com/yourname/rag-system.git
cd rag-system
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env — at minimum set OPENAI_API_KEY (or switch to LLM_PROVIDER=ollama)
```

### 3. Ingest sample documents

```bash
python scripts/ingest_documents.py --dir data/sample
```

### 4. Start the API

```bash
uvicorn main:app --reload --port 8000
```

### 5. Start the Streamlit UI (separate terminal)

```bash
streamlit run frontend/app.py
```

Open http://localhost:8501 to use the chat interface, or hit the API directly:

```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is Retrieval Augmented Generation?"}'
```

---

## Using a Local LLM (Ollama)

No OpenAI key required:

```bash
# 1. Install Ollama: https://ollama.ai
ollama pull mistral

# 2. Update .env
LLM_PROVIDER=ollama
LLM_MODEL=mistral

# 3. Start API normally
uvicorn main:app --reload
```

---

## API Reference

| Method | Endpoint                   | Description                        |
|--------|----------------------------|------------------------------------|
| GET    | `/api/v1/health`           | Liveness check + system config     |
| POST   | `/api/v1/upload-document`  | Ingest a PDF/DOCX/HTML/TXT file    |
| POST   | `/api/v1/query`            | Answer a question using RAG        |

### POST /api/v1/query

**Request:**
```json
{
  "question": "What are the main types of machine learning?",
  "top_k": 5,
  "prompt_variant": "default"
}
```

**Response:**
```json
{
  "question": "What are the main types of machine learning?",
  "answer": "The three main types are supervised, unsupervised, and reinforcement learning...",
  "sources": [
    {
      "chunk_id": "machine_learning_intro_html_0003",
      "file_name": "machine_learning_intro.html",
      "score": 0.8721,
      "excerpt": "In supervised learning, the algorithm is trained on a labelled dataset..."
    }
  ],
  "model": "gpt-4o-mini",
  "total_tokens": 412,
  "retrieval_latency_ms": 12.4,
  "generation_latency_ms": 1234.5,
  "total_latency_ms": 1246.9
}
```

Interactive API docs: http://localhost:8000/docs

---

## Project Structure

```
rag-system/
│
├── config/                    # Settings (Pydantic) + logging config
│   ├── settings.py            #   All env vars with validation
│   └── logging_config.py      #   Structured JSON logging
│
├── ingestion/                 # Document loading and chunking
│   ├── loader.py              #   PDF / DOCX / HTML / TXT loaders
│   ├── cleaner.py             #   Text normalisation and noise removal
│   ├── chunker.py             #   Recursive character text splitter
│   └── pipeline.py            #   Orchestrates load → clean → chunk
│
├── embeddings/                # Vector embedding generation
│   ├── embedder.py            #   SentenceTransformers wrapper + batching
│   └── model_registry.py      #   Model name → dimension mapping
│
├── vectorstore/               # Vector database backends
│   ├── base.py                #   Abstract interface (BaseVectorStore)
│   ├── faiss_store.py         #   FAISS implementation with sidecar metadata
│   └── chroma_store.py        #   ChromaDB implementation
│
├── retrieval/                 # Semantic search
│   ├── retriever.py           #   Query embedding + top-k search
│   └── reranker.py            #   Cross-encoder re-ranking (optional)
│
├── generation/                # LLM answer generation
│   ├── llm_client.py          #   OpenAI + Ollama clients
│   ├── prompt_templates.py    #   Versioned prompt templates
│   └── generator.py           #   Full RAG pipeline orchestrator
│
├── api/                       # FastAPI layer
│   ├── routes.py              #   /health /upload-document /query
│   ├── schemas.py             #   Pydantic request/response models
│   └── dependencies.py        #   Shared singleton injection
│
├── monitoring/                # Observability
│   ├── metrics_tracker.py     #   JSONL query metrics logger
│   └── middleware.py          #   Request latency + X-Process-Time header
│
├── evaluation/                # RAG quality measurement
│   ├── metrics.py             #   Precision@k, relevance, faithfulness
│   └── evaluator.py           #   Batch evaluator + EvaluationReport
│
├── frontend/                  # Streamlit chat UI
│   └── app.py
│
├── scripts/                   # CLI utilities
│   ├── ingest_documents.py    #   Bulk document ingestion
│   └── run_evaluation.py      #   Runs evaluation suite
│
├── tests/
│   ├── unit/                  #   Fast tests, no model loads
│   └── integration/           #   API tests with mocked dependencies
│
├── data/
│   ├── raw/                   #   Drop documents here for ingestion
│   ├── sample/                #   Sample HTML and TXT documents
│   └── processed/             #   Vector index + metrics log (git-ignored)
│
├── main.py                    # FastAPI app factory + lifespan
├── requirements.txt
├── Dockerfile                 # Multi-stage production build
├── Dockerfile.frontend
├── docker-compose.yml
└── .env.example
```

---

## Running Tests

```bash
# All tests
pytest tests/ -v

# Unit tests only (no network, no model loads)
pytest tests/unit/ -v

# With coverage
pytest tests/ --cov=. --cov-report=term-missing
```

---

## Evaluation

```bash
# First ingest the sample docs, then:
python scripts/run_evaluation.py
```

Metrics computed:

| Metric                | Description                                           |
|-----------------------|-------------------------------------------------------|
| Retrieval Precision@K | Fraction of top-k chunks that are relevant            |
| Answer Relevance      | Semantic similarity between question and answer        |
| Context Recall        | Does retrieved context contain the ground-truth answer |
| Faithfulness          | Is the answer grounded in the retrieved context        |

---

## Docker Deployment

```bash
# Build and start all services
docker compose up --build

# API:      http://localhost:8000
# Swagger:  http://localhost:8000/docs
# Frontend: http://localhost:8501

# Tear down
docker compose down
```

For a single-service deployment (API only):

```bash
docker build -t rag-system:latest .
docker run -p 8000:8000 \
  --env-file .env \
  -v $(pwd)/data/processed:/app/data/processed \
  rag-system:latest
```

---

## Switching Embedding Models

Edit `.env`:

```bash
# For higher quality (requires re-ingestion):
EMBEDDING_MODEL=sentence-transformers/all-mpnet-base-v2
EMBEDDING_DIMENSION=768
```

Then re-ingest all documents to rebuild the index with the new model.

---

## Monitoring

Every query appends a JSON line to `data/processed/metrics.jsonl`:

```json
{
  "ts": "2024-10-15T12:34:56.789Z",
  "question_preview": "What is Retrieval Augmented Generation?",
  "latency_ms": 1246.9,
  "tokens": 412,
  "num_sources": 5,
  "error": null
}
```

Analyse with pandas:

```python
import pandas as pd
df = pd.read_json("data/processed/metrics.jsonl", lines=True)
print(df[["latency_ms", "tokens"]].describe())
```

---

## Skills Demonstrated

| Skill                        | Where                                       |
|------------------------------|---------------------------------------------|
| Document processing pipeline | `ingestion/`                                |
| Embedding generation         | `embeddings/`                               |
| Vector search (FAISS/Chroma) | `vectorstore/`                              |
| LLM integration              | `generation/llm_client.py`                  |
| RAG orchestration            | `generation/generator.py`                   |
| REST API (FastAPI)           | `api/`                                      |
| Evaluation framework         | `evaluation/`                               |
| Observability / logging      | `monitoring/`                               |
| Containerised deployment     | `Dockerfile`, `docker-compose.yml`          |
| Production code practices    | Type hints, error handling, env vars, tests |

---

## License

MIT
