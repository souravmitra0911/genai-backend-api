from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from ollama import chat

# Demo knowledge base (static for now)
DOCUMENTS = [
    "Before upgrading Kubernetes, always back up etcd.",
    "Rolling upgrades help minimize downtime.",
    "Check API deprecations before upgrading Kubernetes clusters.",
    "Always test upgrades in a staging environment."
]


def build_vector_store():
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50
    )

    docs = splitter.create_documents(DOCUMENTS)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    return FAISS.from_documents(docs, embeddings)


VECTOR_STORE = build_vector_store()


def rag_answer(question: str) -> str:
    docs = VECTOR_STORE.similarity_search(question, k=3)
    context = "\n".join(d.page_content for d in docs)

    prompt = f"""
Answer the question using ONLY the context below.

Context:
{context}

Question:
{question}
"""

    response = chat(
        model="llama3.2",
        messages=[{"role": "user", "content": prompt}]
    )

    return response["message"]["content"]
