# QuantConnect RAG + Constrained Agent Documentation Assistant

A production-minded Retrieval-Augmented Generation (RAG) system that answers technical questions about QuantConnect’s Python API by grounding responses strictly in official documentation.

This project is intentionally designed to demonstrate applied machine learning engineering, constrained agentic AI design, and production tradeoffs, rather than a black-box chatbot or notebook demo.

---

## Overview

Large Language Models are powerful but unreliable when answering detailed technical questions without grounding. This system addresses that problem by:

- Retrieving relevant documentation excerpts from a large technical corpus (~5,000+ page PDF)
- Forcing the LLM to answer only from retrieved evidence
- Explicitly refusing to answer when sufficient evidence is not available
- Exposing all behavior through a transparent, inspectable API

The result is a trustworthy, debuggable documentation assistant, suitable as a foundation for real production systems.

---

## Key Features

### Retrieval-Augmented Generation (RAG)

- Dense vector search over official QuantConnect documentation
- Query expansion and over-fetching to improve recall
- Score-based filtering and deduplication
- Deterministic and inspectable retrieval pipeline

### Constrained Agentic Behavior

- The LLM is used strictly for reasoning and synthesis
- All actions (retrieval, filtering, refusal) are system-controlled
- No autonomous code execution or unrestricted tool use
- Fail-closed behavior when grounding requirements are not met

### Hallucination Mitigation

- Answers must include citations to document chunk IDs
- Responses without citations are rejected
- When evidence is insufficient, the system returns relevant excerpts instead of guessing

### Local, OpenAI-Compatible LLM Inference

- Uses llama.cpp with quantized GGUF models
- Exposes a standard OpenAI-compatible API
- Runs locally (CPU-first, GPU optional)
- Vendor-agnostic and cost-aware

### Production-Oriented API Design

- FastAPI service with clear endpoints
- Latency and token usage tracking
- Reproducible startup via scripts
- No notebooks required

---

## Architecture (High Level)

User Query  
→ Query Expansion  
→ Vector Retrieval (Chroma)  
→ Ranking + Threshold Filtering  
→ Grounded Prompt Construction  
→ Local LLM (OpenAI-compatible)  
→ Citation Validation / Refusal Logic  
→ Answer + Evidence  

Key design principle: the LLM never decides what to execute — it only reasons over supplied evidence.

---

## API Endpoints

### Health Check

GET /healthz

### Corpus Statistics

GET /stats

### Retrieve Raw Documentation Chunks

POST /retrieve  
Parameters:
- query: string
- k: number of results
- min_score: similarity threshold

### Grounded Question Answering

POST /answer  
Parameters:
- query: string
- k: number of citations
- min_score: similarity threshold
- max_tokens: generation limit

If sufficient evidence exists, /answer returns:
- A synthesized answer
- Explicit citations to documentation chunks

If not, it returns:
- A refusal message
- The most relevant excerpts found

---

## Technology Stack

- Language: Python 3.11
- API Framework: FastAPI + Uvicorn
- Vector Store: Chroma
- Embeddings: Open-source transformer embeddings
- LLM Inference: llama.cpp (vLLM capable)
- Model Example: Qwen 2.5 7B Instruct (Q4 GGUF)
- Environment: Windows 

---

## Why Constrained Agentic Design?

This system is intentionally not a fully autonomous agent.

Instead, it demonstrates a constrained agentic pattern:
- The LLM can reason and synthesize
- The system controls retrieval, thresholds, and execution
- All decisions are observable and debuggable

This avoids common failure modes of autonomous agents:
- Silent hallucinations
- Unbounded tool loops
- Unpredictable costs
- Difficult debugging

In many production environments, controlled agentic behavior is preferable to full autonomy.

---

## What This Project Demonstrates

### Applied Machine Learning

- RAG pipeline design and tuning
- Embedding-based retrieval at scale
- Precision vs recall tradeoffs

### Agentic AI Systems

- Separation of reasoning and execution
- Constrained action spaces
- Fail-closed safety mechanisms

### Production Engineering

- Service-based ML system design
- Observability and metrics
- Hardware- and cost-aware inference
- Reproducible environments

### Practical LLM Safety

- Explicit grounding enforcement
- Citation validation
- Trust boundary design

---

## Getting Started

This project consists of two components:

1. A FastAPI-based RAG service (this repository)
2. An external OpenAI-compatible LLM server (e.g. llama.cpp)

The RAG service does not run the model directly. Instead, it connects to a locally hosted or remote LLM endpoint.

### Prerequisites

- Python 3.11
- Git
- Sufficient disk space for the documentation corpus
- An OpenAI-compatible LLM server (local or remote)
- A corpus for chunking and vectorizing 
    - I write a lot of QC Lean algos so I used https://www.quantconnect.com/docs/v2/writing-algorithms

Recommended:
- llama.cpp for local inference
- A quantized GGUF model (Q4–Q8 range)

---

### Installation

Clone the repository and create a virtual environment:

```
git clone https://github.com/russellghofmann/quantconnect-rag-agent.git
cd quantconnect-rag-agent

python -m venv .venv
source .venv/bin/activate   # Linux / macOS
.venv\Scripts\activate      # Windows

```

### Install python dependencies
```
pip install -r requirements.txt
```
## Running the System 
### 1. Start the LLM Server

This project expects an OpenAI-compatible `/v1/chat/completions` endpoint.

Example using llama.cpp (CPU):

```
python -m llama_cpp.server \
  --model /path/to/qwen2.5-7b-instruct-q4_k_m.gguf \
  --host 127.0.0.1 \
  --port 8001 \
  --n_ctx 4096 \
  --n_threads 8
```
GPU acceleration is optional and depends on your llama.cpp build. 

### Start the RAG API

From the project root:
```
uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Health check:
```
curl http://127.0.0.1:8000/healthz
```

### 3. Query the System

Example Grounded Question:

```
curl -X POST http://127.0.0.1:8000/answer \
  -H "Content-Type: application/json" \
  -d '{
    "query": "How do I schedule a function daily at market open in QuantConnect Python?",
    "k": 5,
    "min_score": 0.7,
    "max_tokens": 200
  }'
```
If sufficient evidence exists, the system returns:
- A grounded answer
- Explicit citations to documentation chunks

If not, it returns:
- A refusal message
- The most relevant excerpts found

---
## Caveats & Design Assumptions

- This system was built around a single large, internally consistent technical document (~5,000 pages).
- PDF extraction quality is highly dependent on document formatting.
- Chunking strategy assumes relatively uniform prose and code style.
- A more heterogeneous corpus would require:
  - Adaptive chunk sizing
  - Metadata-aware retrieval
  - Possibly multiple embedding models
- The LLM is intentionally constrained and may refuse to answer even when a human could infer the solution.

These tradeoffs were made deliberately to prioritize correctness, transparency, and debuggability over recall or conversational fluency.
---

## Acceptable Use

You are free to use and modify this code for your own use. 

