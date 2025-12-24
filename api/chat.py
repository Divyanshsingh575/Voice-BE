import asyncio
import json
import os
import time
import psutil
from typing import List

import ollama
import redis.asyncio as redis
import chromadb
from fastapi import FastAPI, APIRouter
from pydantic import BaseModel, Field
from langchain_community.document_loaders import PyMuPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from together import AsyncTogether
from core.config import settings

CHAT_MODEL = "llama3"
EMBED_MODEL = "mxbai-embed-large"
PHYSICAL_CORES = psutil.cpu_count(logical=False) or 4
get_setting = settings()

def is_greeting(msg: str) -> bool:
    msg = msg.lower().strip()
    return msg in {
        "hi", "hello", "hey",
        "how are you", "how r you",
        "thanks", "thank you",
        "bye", "goodbye",
        "ok", "okay"
    }



def enforce_single_sentence(text: str) -> str:
    for sep in [".", "!", "?"]:
        if sep in text:
            return text.split(sep)[0].strip() + sep
    return text.strip()


class RAGManager:
    def __init__(self, db_path="./chroma_db", collection_name="dubai_mall_knowledge"):
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection = self.client.get_or_create_collection(name=collection_name)

    async def embed(self, text: str, query: bool) -> List[float]:
        prompt = f"Represent this sentence for searching relevant passages: {text}" if query else text
        return ollama.embeddings(model=EMBED_MODEL, prompt=prompt)["embedding"]

    async def query(self, question: str) -> str:
        vec = await self.embed(question, query=True)
        result = self.collection.query(query_embeddings=[vec], n_results=4)
        docs = result.get("documents", [[]])[0]
        return docs[0] if docs else ""

    async def index_documents(self, folder: str) -> bool:
        if not os.path.exists(folder):
            return False

        docs = []
        for file in os.listdir(folder):
            path = os.path.join(folder, file)
            loader = PyMuPDFLoader(path) if file.endswith(".pdf") else TextLoader(path)
            docs.extend(loader.load())

        splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=40)
        chunks = splitter.split_documents(docs)

        for i, chunk in enumerate(chunks):
            emb = await self.embed(chunk.page_content, query=False)
            self.collection.upsert(
                ids=[f"dubai_{i}_{int(time.time())}"],
                embeddings=[emb],
                documents=[chunk.page_content]
            )
        return True

# ==================== LLM ENGINE ====================


# Replace with your actual API key
TOGETHER_API_KEY = get_setting.TOGETHER_API_KEY

class LLMEngine:
    def __init__(self):
        self.chat_model = "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"
        self.client = AsyncTogether(api_key=TOGETHER_API_KEY)
        
        # Identity focused dynamic prompt (Kept exactly as requested)
        self.system_prompt = (
            "You are Hiteshi, the ultimate Dubai Mall concierge. "
            "Use the provided context and conversation history to answer. "
            "Answer in two three line warm, helpful, and emotional sentence. "
            "If info is missing, say you're checking with the mall team."
            "only use the provided context and conversation history to answer."
            "do not use the global knowlage to answer."
        )

    async def rewrite_query(self, question: str, history: List[dict]) -> str:
        """Ab yeh poori history scan karega taaki context miss na ho"""
        if len(history) == 0:
            return question

        # Pehle sirf last_msg tha, ab poora context string banaya hai
        full_history_text = "\n".join([f"{m['role']}: {m['content']}" for m in history])
        
        rewrite_prompt = (
            f"Based on the entire conversation history, rewrite this user question to be a complete search query.\n"
            f"History: {full_history_text}\n"
            f"User: {question}\n"
            f"Complete Query:"
        )

        res = await self.client.chat.completions.create(
            model=self.chat_model,
            messages=[{"role": "user", "content": rewrite_prompt}],
            max_tokens=50,
            temperature=0.1 
        )
        return res.choices[0].message.content.strip()

    async def chat(self, question: str, context: str, history: List[dict]) -> str:
        # Ab history_str mein slice [-3:] hata diya hai taaki poori chat include ho
        history_str = "\n".join([f"{m['role']}: {m['content']}" for m in history])

        # Dynamic Prompt with Permanent Global Knowledge Restriction (Kept exactly same)
        system_instruction = (
            f"You are Hiteshi, the dedicated concierge of Dubai Mall. "
            f"Your expertise is EXCLUSIVELY limited to Dubai Mall services, shopping, and experiences.\n\n"
            f"CONVERSATION HISTORY:\n{history_str}\n\n"
            f"MALL DIRECTORY DATA (Your Only Source):\n{context}\n\n"
            f"GUEST QUESTION: {question}\n\n"
            f"STRICT RULES:\n"
            f"1. GROUNDING: Use ONLY the provided MALL DIRECTORY DATA to answer. Do not use any outside knowledge.\n"
            f"2. RESTRICTION: If the question is not about Dubai Mall, or if the information is not in the DIRECTORY DATA, "
            f"strictly respond: 'I am sorry, I do not have information about that. I am here to assist you with Dubai Mall specifically.'\n"
            f"3. NO GLOBAL KNOWLEDGE: Do not answer questions about history, science, celebrities, or other topics unless they are directly inside the context.\n"
            f"4. RESPONSE STYLE: Use 1 to 2 graceful sentences. Keep it warm but firm on the mall-only rule."
        )

        print(f"DEBUG - Context passed: {context}")

        # Together AI call with full context
        res = await self.client.chat.completions.create(
            model=self.chat_model,
            messages=[{"role": "system", "content": system_instruction}],
            max_tokens=150,
            temperature=0.2,
            stop=["<|eot_id|>", "<|ref_id|>"] 
        )

        return res.choices[0].message.content.strip()


class MemoryManager:
    def __init__(self):
        self.redis = redis.from_url("redis://localhost:6379", decode_responses=True)
    async def get_history(self, session_id: str) -> List[dict]:
        raw = await self.redis.lrange(f"mem:{session_id}", 0, -1)
        return [json.loads(x) for x in reversed(raw)]

    async def add(self, session_id: str, role: str, content: str):
        await self.redis.lpush(
            f"mem:{session_id}",
            json.dumps({"role": role, "content": content})
        )
        await self.redis.ltrim(f"mem:{session_id}", 0, 100)

app = FastAPI(title="Hiteshi Dubai Mall Bot")
router = APIRouter(prefix="/api", tags=["chat"])

rag = RAGManager()
llm = LLMEngine()
memory = MemoryManager()

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    session_id: str = "guest_123"

class ChatResponse(BaseModel):
    status: str
    message: str
    latency_ms: int

@router.post("/chat", response_model=ChatResponse)
async def handle_chat(req: ChatRequest):
    start = time.perf_counter()

    if is_greeting(req.message):
        return ChatResponse(status="success", message="Welcome! I'm Hiteshi, your expert Dubai Mall guide.", latency_ms=0)

    history = await memory.get_history(req.session_id)
    search_query = await llm.rewrite_query(req.message, history)
    context = await rag.query(search_query)
    answer = await llm.chat(req.message, context, history)
    asyncio.create_task(memory.add(req.session_id, "user", req.message))
    asyncio.create_task(memory.add(req.session_id, "assistant", answer))

    return ChatResponse(status="success", message=answer, latency_ms=int((time.perf_counter() - start) * 1000))

@router.post("/refresh_knowledge")
async def refresh():
    ok = await rag.index_documents("./uploads")
    return {"status": "success" if ok else "error"}

app.include_router(router)
 