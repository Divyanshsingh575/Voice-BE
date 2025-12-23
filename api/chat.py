import asyncio
import json
import os
import time
import psutil
from typing import List
import httpx
import redis.asyncio as redis
import chromadb
from fastapi import FastAPI, APIRouter
from pydantic import BaseModel, Field
from langchain_community.document_loaders import PyMuPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
CHAT_MODEL = "phi3"
EMBED_MODEL = "mxbai-embed-large" 
PHYSICAL_CORES = psutil.cpu_count(logical=False) or 4

app = FastAPI(title="Hiteshi Dubai Mall Bot")
router = APIRouter(prefix="/api", tags=["chat"])

http_client = httpx.AsyncClient(base_url=OLLAMA_BASE_URL, timeout=30.0)
r = redis.from_url("redis://localhost:6379", decode_responses=True)
db_client = chromadb.PersistentClient(path="./chroma_db")
collection = db_client.get_or_create_collection(name="dubai_mall_knowledge")

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    session_id: str = Field(default="guest_123")

class ChatResponse(BaseModel):
    status: str
    message: str
    latency_ms: int

async def get_fast_embedding(text: str):
    resp = await http_client.post("/api/embeddings", json={
        "model": EMBED_MODEL,
        "prompt": text,
        "keep_alive": -1 
    })
    return resp.json().get("embedding")

async def query_rag(user_msg: str):
    vector = await get_fast_embedding(user_msg)
    if not vector: return ""
    results = collection.query(query_embeddings=[vector], n_results=1)
    docs = results.get("documents", [[]])[0]
    return docs[0] if docs else ""

@router.post("/chat", response_model=ChatResponse)
async def handle_chat(payload: ChatRequest):
    start_time = time.perf_counter()
    
    user_input = payload.message.lower().strip()
    if user_input in ["hey", "hi", "hello"]:
        return ChatResponse(
            status="success", 
            message="Hey! I am Hiteshi, a bot made for Dubai Mall, and I am absolutely delighted to assist you today!", 
            latency_ms=0
        )

    context_task = query_rag(payload.message)
    history_task = r.lrange(f"mem:{payload.session_id}", 0, 1)
    context, raw_history = await asyncio.gather(context_task, history_task)

    system_msg = (
        "You are Hiteshi, a warm human concierge for Dubai Mall. "
        "Use human-like fillers like 'Oh!', 'Ah, certainly', or 'Hmm'. "
        "STRICT RULE: You MUST answer in ONLY ONE single, emotional sentence. "
        "Do not list things. Do not use bullet points. Only one graceful sentence."
    )
    
    messages = [{"role": "system", "content": system_msg}]
    for m in reversed(raw_history):
        messages.append(json.loads(m))
        
    messages.append({"role": "user", "content": f"Context: {context}\n\nQuestion: {payload.message}"})

    response = await http_client.post("/api/chat", json={
        "model": CHAT_MODEL,
        "messages": messages,
        "stream": False,
        "keep_alive": -1,
        "options": {
            "num_predict": 45,
            "num_thread": PHYSICAL_CORES,
            "num_ctx": 1024,
            "temperature": 0.4,
            "stop": ["\n", "."]
        }
    })
    
    answer = response.json()["message"]["content"].strip()
    if not answer.endswith(('.', '!', '?')):
        answer += "!"

    asyncio.create_task(r.lpush(f"mem:{payload.session_id}", json.dumps({"role": "user", "content": payload.message})))
    asyncio.create_task(r.lpush(f"mem:{payload.session_id}", json.dumps({"role": "assistant", "content": answer})))
    asyncio.create_task(r.ltrim(f"mem:{payload.session_id}", 0, 10))

    latency = int((time.perf_counter() - start_time) * 1000)
    return ChatResponse(status="success", message=answer, latency_ms=latency)

@router.post("/refresh_knowledge")
async def refresh_knowledge():
    upload_path = "./uploads"
    if not os.path.exists(upload_path): return {"status": "error"}
    docs = []
    for f in os.listdir(upload_path):
        p = os.path.join(upload_path, f)
        loader = PyMuPDFLoader(p) if f.endswith(".pdf") else TextLoader(p)
        docs.extend(loader.load())
    splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=40)
    chunks = splitter.split_documents(docs)
    for i, chunk in enumerate(chunks):
        embedding = await get_fast_embedding(chunk.page_content)
        collection.upsert(
            ids=[f"doc_{i}_{int(time.time())}"],
            embeddings=[embedding],
            documents=[chunk.page_content]
        )
    return {"status": "success"}

app.include_router(router)