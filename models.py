from pydantic import BaseModel


class ChatRequest(BaseModel):
    prompt: str


class RagRequest(BaseModel):
    question: str
