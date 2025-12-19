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

## What I Would Do Next in Production

- Add a lightweight planner step for explicit action selection
- Introduce structured logging with request IDs
- Add automated evaluation for grounding accuracy
- Support incremental corpus updates
- Add authentication and rate limiting

---

## Motivation

This project was built to explore how LLM-powered systems should behave in real production environments, where correctness, transparency, and trust matter more than flashy demos.

---

## Acceptable Use

You are free to use and modify this code for your own use. 

A quick note: This was built to handle a signle onerous 5000 page technical document, however consistency of style throughout the document simplified extraction and chunking - if using this with a diverse corpus the document ingestion and chunking will need to be tweaked.

