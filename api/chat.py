import asyncio
import json
import os
import time
import psutil
import uuid
from datetime import datetime, timezone
from typing import List
from fastapi import APIRouter, BackgroundTasks, Depends, FastAPI, HTTPException, Query, status
import ollama
import redis.asyncio as redis
import chromadb
from pydantic import BaseModel, Field
from langchain_community.document_loaders import PyMuPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from together import AsyncTogether
from core.config import Settings
from sqlalchemy import select, desc
from sqlalchemy.ext.asyncio import AsyncSession

from database.session import get_async_session
from dependencies.auth import get_current_user
from models.chat_message import ChatMessage
from models.chat_conversation import ChatConversation
from models.user import User
from models.user_session import UserSession
import json
import asyncio
import os
import logging

# Configure logging for terminal visibility
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
CHAT_MODEL = "llama3"
EMBED_MODEL = "mxbai-embed-large"
PHYSICAL_CORES = psutil.cpu_count(logical=False) or 4
get_setting = Settings()

app = FastAPI(title="Hiteshi Dubai Mall Bot")
# Global state tracker
indexing_status = {
    "percentage": 0,
    "status": "idle",
}

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)
    target_language: str = "en-US"

class ChatResponse(BaseModel):
    status: str
    message: str
    latency_ms: int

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

    async def index_documents(self, folder: str) -> dict:
        if not os.path.exists(folder):
            return {"success": False, "error": "Uploads folder does not exist"}

        docs = []
        files_processed = []
        files_skipped = []
        
        for file in os.listdir(folder):
            path = os.path.join(folder, file)
            _, ext = os.path.splitext(file)
            ext = ext.lower()
            if ext == ".pdf":
                loader = PyMuPDFLoader(path)
                files_processed.append(file)
            elif ext == ".txt":
                loader = TextLoader(path)
                files_processed.append(file)
            else:
                files_skipped.append(file)
                continue
            docs.extend(loader.load())

        if not docs:
            return {
                "success": False, 
                "error": "No supported documents found",
                "files_processed": files_processed,
                "files_skipped": files_skipped
            }

        splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=40)
        chunks = splitter.split_documents(docs)

        for i, chunk in enumerate(chunks):
            emb = await self.embed(chunk.page_content, query=False)
            self.collection.upsert(
                ids=[f"dubai_{i}_{int(time.time())}"],
                embeddings=[emb],
                documents=[chunk.page_content]
            )
        
        return {
            "success": True,
            "files_processed": files_processed,
            "files_skipped": files_skipped,
            "total_chunks": len(chunks),
            "total_documents": len(docs)
        }
    
    def get_status(self) -> dict:
        try:
            count = self.collection.count()
            return {
                "collection_exists": True,
                "total_documents": count,
                "collection_name": self.collection.name
            }
        except Exception as e:
            return {
                "collection_exists": False,
                "error": str(e)
            }
    
    def clean_knowledge_base(self) -> dict:
        try:
            count_before = self.collection.count()
            self.collection.delete()
            # Recreate empty collection
            self.collection = self.client.get_or_create_collection(name="dubai_mall_knowledge")
            return {
                "success": True,
                "documents_deleted": count_before,
                "message": "Knowledge base cleaned successfully"
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }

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
            "Do not use the global knowledge to answer."
            "Strictly answer in one or two line warm, helpful, and emotional sentence. "
            "If info is missing, say you're checking with the mall team. "
            "Only use the provided context and conversation history to answer. "
            "Maintain the warm, helpful, and emotional tone throughout."
        )

    async def rewrite_query(self, question: str, history: List[dict]) -> str:
        """Ab yeh poori history scan karega taaki context miss na ho"""
        if len(history) == 0:
            return question

        full_history_text = "\n".join([f"{m['role']}: {m['content']}" for m in history])
        
        rewrite_prompt = (
            f"Based on the entire conversation history, rewrite this user question to be a complete search query. and please understand the intent of the user from the conversation.\n"
            f"History: {full_history_text}\n"
            f"User: {question}\n"
            f"Complete Query:"
        )

        res = await self.client.chat.completions.create(
            model=self.chat_model,
            messages=[{"role": "user", "content": rewrite_prompt}],
            max_tokens=750,
            temperature=0.1 
        )
        return res.choices[0].message.content.strip()

    async def chat(self, question: str, context: str, history: List[dict], target_lang: str) -> str:
        # 1. Map the technical locale to a name Llama understands
        lang_map = {
            "ar": "Arabic (العربية)",
            "hi": "Hindi (हिन्दी)",
            "en": "English"
        }
        human_lang = lang_map.get(target_lang, "English")

        # 2. Re-write the System Instruction to be more forceful
        system_instruction = (
            f"You are Hiteshi, the dedicated concierge of Dubai Mall. "
            f"CRITICAL RULE: Your response MUST be written in {human_lang}."
            f"YOU ARE A FEMALE CONCIERGE, SO RESPOND IN A FEMALE TONE AND STYLE."
            f"Stick to the rule: Do not use any Global Knowledge - only use the provided mall directory data."
            f"If user ask some thing else out of 'Dubai mall', just say I do not have any specific knowledge about that."
            f"If the language is Arabic, use Arabic script. If Hindi, use Devanagari script. "
            f"do not change the language use say in text input to change the language, stick to the {human_lang}"
            f"Even though the 'MALL DIRECTORY DATA' is in any language, you must translate it into {human_lang} for the guest.\n\n"
            f"MALL DIRECTORY DATA (Your Only Source):\n{context}\n\n"
            f"STRICT RULES:\n"
            f"Answer in One or two small sentace only"
            f"1. TRANSLATION: Always translate the information from the context into {human_lang}.\n"
            f"2. GROUNDING: Use ONLY the provided data and the conversation history. Do not use outside knowledge.\n"
            f"3. STYLE: Strictly use one or two line warm, helpful sentences in {human_lang}.\n"
            f"4. Do not add any asterisks or formatting.\n"
        )
        print(context)

        # 3. Build the full message list including history
        # Start with the system instruction
        messages = [{"role": "system", "content": system_instruction}]
        
        # Add all previous history messages
        for msg in history:
            messages.append({"role": msg["role"], "content": msg["content"]})
            
        # Add the current user question
        messages.append({"role": "user", "content": question})

        # 4. Together AI call (passing the full messages list)
        res = await self.client.chat.completions.create(
            model=self.chat_model,
            messages=messages, 
            max_tokens=950,
            temperature=0.1,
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


router = APIRouter(prefix="/api", tags=["chat"])

rag = RAGManager()
llm = LLMEngine()
memory = MemoryManager()



@router.post("/chat", response_model=ChatResponse)
async def handle_chat(
    req: ChatRequest,
    session: AsyncSession = Depends(get_async_session),
    current_user: User = Depends(get_current_user),
):
    start = time.perf_counter()

    if is_greeting(req.message):
        return ChatResponse(status="success", message="Welcome! I'm Chandramukhi, your expert Dubai Mall guide.", latency_ms=0)

    try:
        session_uuid = uuid.UUID(req.session_id)
    except (TypeError, ValueError):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid session_id",
        )

    result = await session.execute(select(UserSession).where(UserSession.id == session_uuid))
    user_session = result.scalar_one_or_none()
    if user_session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found",
        )

    if user_session.user_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Session does not belong to current user",
        )

    if user_session.expires_at is not None and user_session.expires_at <= datetime.now(timezone.utc):
        if user_session.ended_at is None:
            user_session.ended_at = datetime.now(timezone.utc)
            await session.commit()
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session expired. Please login again.",
        )

    history = await memory.get_history(req.session_id)
    search_query = await llm.rewrite_query(req.message, history)
    context = await rag.query(search_query)
    answer = await llm.chat(req.message, context, history, req.target_language)
    asyncio.create_task(memory.add(req.session_id, "user", req.message))
    asyncio.create_task(memory.add(req.session_id, "assistant", answer))

    # Save in new ChatConversation model (single row with user_id, session_id, input & output)
    conversation_json = json.dumps({
        "user": req.message,
        "assistant": answer,
        "timestamp": datetime.now(timezone.utc).isoformat()
    })
    
    chat_conversation = ChatConversation(
        user_id=current_user.id,
        session_id=session_uuid,
        user_input=req.message,
        assistant_output=answer,
        conversation_json=conversation_json
    )
    session.add(chat_conversation)
    
    # Also save in old ChatMessage model for backward compatibility
    session.add(ChatMessage(session_id=session_uuid, role="user", content=req.message))
    session.add(ChatMessage(session_id=session_uuid, role="assistant", content=answer))
    
    await session.commit()

    return ChatResponse(status="success", message=answer, latency_ms=int((time.perf_counter() - start) * 1000))


@router.post("/refresh_knowledge")
async def refresh(background_tasks: BackgroundTasks):
    uploads_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "uploads"))
    
    # 1. Immediate Folder Check
    if not os.path.exists(uploads_dir):
        return {"status": "error", "message": "Upload folder not found"}
    
    if not os.listdir(uploads_dir):
        logger.info(">>> Refresh skipped: Uploads folder is empty.")
        return {"status": "error", "message": "Upload folder is empty"}

    # 2. Prevent Duplicate Tasks
    if indexing_status["status"] == "processing":
        return {"status": "busy", "message": "Refresh already in progress"}

    # 3. Setup Status
    indexing_status["status"] = "processing"
    indexing_status["percentage"] = 0
    indexing_status["message"] = "Preparing to index documents..."

    # 4. Use FastAPI BackgroundTasks to run the logic
    background_tasks.add_task(background_refresh_logic, uploads_dir)
    
    return {
        "status": "started",
        "message": "Knowledge base refresh is now running in the background"
    }

def background_refresh_logic(uploads_dir: str):
    """
    Standard synchronous or asynchronous function. 
    FastAPI handles the execution so the API remains responsive.
    """
    try:
        logger.info(">>> [TERMINAL] Background Refresh: Starting...")
        
        # Update progress for Status API
        indexing_status["percentage"] = 20
        indexing_status["message"] = "Scanning files and generating embeddings..."
        
        # NOTE: If your rag.index_documents is 'async', 
        # use: asyncio.run(rag.index_documents(uploads_dir)) 
        # or change this function to 'async def'
        import asyncio
        result = asyncio.run(rag.index_documents(uploads_dir))
        
        # Final update
        indexing_status["percentage"] = 100
        indexing_status["status"] = "completed"
        indexing_status["message"] = "Index updated successfully"
        logger.info(f">>> [TERMINAL] Refresh Complete: {result}")

    except Exception as e:
        indexing_status["status"] = "failed"
        indexing_status["percentage"] = 0
        indexing_status["message"] = f"Error: {str(e)}"
        logger.error(f">>> [TERMINAL] Refresh Failed: {e}")

@router.get("/knowledge_status")
async def knowledge_status():
    # This will now return the live updates from the background task
    return {
        "progress": indexing_status["percentage"],
        "status": indexing_status["status"],
    }


@router.post("/save_conversation")
async def save_conversation(
    user_input: str,
    assistant_output: str,
    session_id: str,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_async_session),
):
    """Save a conversation in ChatConversation model"""
    try:
        session_uuid = uuid.UUID(session_id)
    except (TypeError, ValueError):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid session_id",
        )
    
    # Verify session belongs to current user
    session_result = await session.execute(
        select(UserSession).where(UserSession.id == session_uuid)
    )
    user_session = session_result.scalar_one_or_none()
    
    if user_session is None or user_session.user_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid session or session does not belong to user",
        )
    
    # Create conversation JSON
    conversation_json = json.dumps({
        "user": user_input,
        "assistant": assistant_output,
        "timestamp": datetime.now(timezone.utc).isoformat()
    })
    
    # Save conversation
    chat_conversation = ChatConversation(
        user_id=current_user.id,
        session_id=session_uuid,
        user_input=user_input,
        assistant_output=assistant_output,
        conversation_json=conversation_json
    )
    session.add(chat_conversation)
    await session.commit()
    await session.refresh(chat_conversation)
    
    return {
        "status": "success",
        "conversation_id": chat_conversation.id,
        "message": "Conversation saved successfully"
    }


@router.get("/get_conversations")
async def get_conversations(
    limit: int = Query(default=50, ge=1, le=200),
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_async_session),
):
    """Get all conversations for the current user"""
    stmt = (
        select(ChatConversation)
        .where(ChatConversation.user_id == current_user.id)
        .order_by(desc(ChatConversation.created_at))
        .limit(limit)
    )
    result = await session.execute(stmt)
    conversations = result.scalars().all()
    
    return {
        "user_id": current_user.id,
        "conversations": [
            {
                "id": conv.id,
                "session_id": str(conv.session_id),
                "user_input": conv.user_input,
                "assistant_output": conv.assistant_output,
                "conversation_json": conv.conversation_json,
                "created_at": conv.created_at,
                "updated_at": conv.updated_at,
            }
            for conv in conversations
        ],
    }


@router.get("/get_all_conversations")
async def get_all_conversations(
    limit: int = Query(default=50, ge=1, le=200),
    
    session: AsyncSession = Depends(get_async_session),
):
    """Get all conversations for the current user"""
    stmt = (
        select(ChatConversation)
    
        .order_by(desc(ChatConversation.created_at))
        .limit(limit)
    )
    result = await session.execute(stmt)
    conversations = result.scalars().all()
    
    return {
       
        "conversations": [
            {
                "id": conv.id,
                "session_id": str(conv.session_id),
                "user_input": conv.user_input,
                "assistant_output": conv.assistant_output,
                "conversation_json": conv.conversation_json,
                "created_at": conv.created_at,
                "updated_at": conv.updated_at,
            }
            for conv in conversations
        ],
    }