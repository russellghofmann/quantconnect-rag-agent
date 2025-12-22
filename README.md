# QuantConnect RAG + Constrained Agent Documentation Assistant

This project implements a local, production-oriented documentation assistant for QuantConnect’s Python (Lean) API using Retrieval-Augmented Generation (RAG).

It was built to support day-to-day development of QuantConnect algorithms, where general-purpose LLMs frequently struggle due to:
- The size of the API surface
- Domain-specific conventions
- Numerous edge cases and helper functions
- Inconsistent results when relying on model “memory” rather than documentation

Instead of relying on model recall, this system answers questions by grounding responses strictly in official QuantConnect documentation.

---

## Overview

Large language models are effective at reasoning, but unreliable when answering detailed technical questions without grounding. This is especially noticeable when working with large, idiosyncratic APIs such as QuantConnect Lean.

This system addresses that by:

- Retrieving relevant excerpts from the official documentation corpus (~5,000+ pages)
- Constructing prompts that include only retrieved evidence
- Enforcing that answers must be supported by citations
- Refusing to answer when sufficient evidence is not available

The result is a tool that behaves more like a **deterministic documentation assistant** than a conversational chatbot.

---

## Key Capabilities

### Retrieval-Augmented Question Answering

- Dense vector search over official QuantConnect documentation
- Query expansion and over-fetching to improve recall
- Score-based filtering and deduplication
- Deterministic retrieval pipeline with inspectable intermediate steps

### Grounded Responses Only

- The language model is used only for synthesis and explanation
- All responses must cite specific documentation chunks
- Responses without sufficient evidence are rejected
- When evidence is weak, the system returns relevant excerpts instead of guessing

### Local, OpenAI-Compatible Inference

- Designed to work with local LLMs via `llama.cpp`
- Uses a standard OpenAI-compatible API interface
- CPU-first, GPU optional
- No dependency on hosted proprietary APIs

### Service-Oriented Design

- Exposed as a FastAPI service
- Clear request/response boundaries
- Observable behavior suitable for debugging and iteration
- Designed to be used as a local development tool

---

## High-Level Architecture

User Query  
→ Query Expansion  
→ Vector Retrieval (Chroma)  
→ Ranking + Threshold Filtering  
→ Grounded Prompt Construction  
→ Local LLM (OpenAI-compatible)  
→ Citation Validation / Refusal Logic  
→ Answer + Evidence  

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
- The LLM is intentionally constrained and may refuse to answer even when a human could infer the solution; this is intentional.

Correctness, transparency, and debuggability were prioritized over conversational fluency.

---

## Intended Use

This project is intended as:
- A local development aid when working with QuantConnect Lean
- A reference implementation of a grounded RAG system
- A foundation for building similar assistants for other large technical APIs


**It is not intended to replace official documentation or serve as a general chatbot.**

---
## License & Use

You are free to use and modify this code for your own purposes.

