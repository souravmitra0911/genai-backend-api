from fastapi import FastAPI
from ollama import chat
from models import ChatRequest, RagRequest
from rag import rag_answer

app = FastAPI(title="GenAI Backend API")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat")
def chat_endpoint(req: ChatRequest):
    response = chat(
        model="llama3.2",
        messages=[{"role": "user", "content": req.prompt}]
    )
    return {"answer": response["message"]["content"]}


@app.post("/rag")
def rag_endpoint(req: RagRequest):
    answer = rag_answer(req.question)
    return {"answer": answer}
