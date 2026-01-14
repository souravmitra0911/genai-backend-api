# GenAI Backend API

A production-style GenAI backend service exposing chat and RAG endpoints using FastAPI and a local LLM.

## Endpoints
- GET /health
- POST /chat
- POST /rag

## Tech Stack
- FastAPI
- LangChain
- FAISS
- Ollama (local LLM)

## How to Run

```bash
pip install -r requirements.txt
uvicorn app:app --reload
