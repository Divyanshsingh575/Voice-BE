# from __future__ import annotations

# import asyncio
# import base64
# import os
# import tempfile
# import uuid

# from fastapi import APIRouter, HTTPException
# from pydantic import BaseModel
# from starlette.concurrency import run_in_threadpool

# from api.chat import llm, memory, rag
# from core.config import settings


# router = APIRouter(tags=["voice"])


# class ChatRequest(BaseModel):
#     message: str
#     session_id: str | None = None
#     language: str | None = None
#     target_language: str | None = None


# def _get_sync_together_client():
#     if not settings.TOGETHER_API_KEY:
#         raise HTTPException(status_code=500, detail="Missing TOGETHER_API_KEY")

#     try:
#         from together import Together
#     except Exception as exc:  # pragma: no cover
#         raise HTTPException(status_code=500, detail="Together SDK is not installed. Install package 'together'.") from exc

#     return Together(api_key=settings.TOGETHER_API_KEY)


# async def _synthesize_edge_mp3_bytes(*, text: str, voice: str) -> bytes:
#     try:
#         import edge_tts
#     except Exception as exc:  # pragma: no cover
#         raise RuntimeError("edge-tts is not installed. Install package 'edge-tts'.") from exc

#     tmp_path: str | None = None
#     try:
#         with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
#             tmp_path = tmp.name

#         communicate = edge_tts.Communicate(text=text, voice=voice)
#         await communicate.save(tmp_path)

#         with open(tmp_path, "rb") as f:
#             return f.read()
#     finally:
#         if tmp_path:
#             try:
#                 os.remove(tmp_path)
#             except OSError:
#                 pass


# def _synthesize_together_wav_bytes(*, text: str, language: str) -> bytes:
#     client = _get_sync_together_client()

#     response = client.audio.speech.create(
#         model="cartesia/sonic",
#         input=text,
#         voice="indian lady",
#         language=language,
#         stream=False,
#     )

#     tmp_path: str | None = None
#     try:
#         with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
#             tmp_path = tmp.name

#         response.stream_to_file(tmp_path)
#         with open(tmp_path, "rb") as f:
#             return f.read()
#     finally:
#         if tmp_path:
#             try:
#                 os.remove(tmp_path)
#             except OSError:
#                 pass


# @router.post("/api/voice-chat")
# async def voice_chat(request: ChatRequest):
#     session_id = request.session_id or str(uuid.uuid4())
#     target_lang = (request.language or request.target_language or "en").strip() or "en"

#     history = await memory.get_history(session_id)
#     search_query = await llm.rewrite_query(request.message, history)
#     context = await rag.query(search_query)
#     bot_text = await llm.chat(request.message, context, history, target_lang)

#     asyncio.create_task(memory.add(session_id, "user", request.message))
#     asyncio.create_task(memory.add(session_id, "assistant", bot_text))

#     audio_bytes: bytes
#     audio_mime: str

#     if target_lang.lower().startswith("ar"):
#         try:
#             audio_bytes = await _synthesize_edge_mp3_bytes(text=bot_text, voice="ar-IQ-BasselNeural")
#         except RuntimeError as exc:
#             raise HTTPException(status_code=500, detail=str(exc)) from exc
#         except Exception as exc:
#             raise HTTPException(status_code=502, detail=f"Edge TTS generation failed: {exc}") from exc

#         audio_mime = "audio/mpeg"
#     else:
#         try:
#             audio_bytes = await run_in_threadpool(_synthesize_together_wav_bytes, text=bot_text, language=target_lang)
#         except HTTPException:
#             raise
#         except Exception as exc:
#             raise HTTPException(status_code=502, detail=f"TTS generation failed: {exc}") from exc

#         audio_mime = "audio/wav"

#     audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")

#     return {
#         "session_id": session_id,
#         "language": target_lang,
#         "text": bot_text,
#         "audio_base64": audio_b64,
#         "audio_mime": audio_mime,
#     }


from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import tempfile
import uuid
from typing import Any, AsyncIterator

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
from starlette.responses import StreamingResponse

from api.chat import llm, memory, rag
from core.config import settings

router = APIRouter(tags=["voice"])


# =========================
# Request model
# =========================
class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None
    language: str | None = None
    target_language: str | None = None


def _normalize_lang(lang: str | None) -> str:
    return (lang or "en").strip().lower() or "en"


def _build_llm_messages(*, question: str, context: str, history: list[dict], target_lang: str) -> list[dict[str, str]]:
    lang_map = {
        "ar": "Arabic (العربية)",
        "hi": "Hindi (हिन्दी)",
        "en": "English",
    }
    human_lang = lang_map.get(target_lang, "English")

    system_instruction = (
        f"You are Hiteshi, the dedicated concierge of Dubai Mall. "
        f"CRITICAL RULE: Your response MUST be written in {human_lang}."
        f"YOU ARE A FEMALE CONCIERGE, SO RESPOND IN A FEMALE TONE AND STYLE."
        f"Do not use any Global Knowledge - only use the provided mall directory data."
        f"If user ask some thing else just say i do not have any specific knowladge about that."
        f"If the language is Arabic, use Arabic script. If Hindi, use Devanagari script. "
        f"do not change the language use say in text input to change the languge stick to the {human_lang}"
        f"Even though the 'MALL DIRECTORY DATA' is in any languge, you must translate it into {human_lang} for the guest.\n\n"
        f"MALL DIRECTORY DATA (Your Only Source):\n{context}\n\n"
        f"STRICT RULES:\n"
        f"Answer in One small sentace only"
        f"1. TRANSLATION: Always translate the information from the context into {human_lang}.\n"
        f"2. GROUNDING: Use ONLY the provided data and the conversation history. Do not use outside knowledge.\n"
        f"3. STYLE: Strictly use one line warm, helpful sentences in {human_lang}.\n"
        f"4. Do not add any asterisks or formatting.\n"
    )

    messages: list[dict[str, str]] = [{"role": "system", "content": system_instruction}]
    for msg in history:
        if isinstance(msg, dict) and "role" in msg and "content" in msg:
            messages.append({"role": str(msg["role"]), "content": str(msg["content"])})
    messages.append({"role": "user", "content": question})
    return messages


async def _iter_llm_text(*, question: str, context: str, history: list[dict], target_lang: str) -> AsyncIterator[str]:
    if not hasattr(llm, "client") or not hasattr(llm, "chat_model"):
        raise RuntimeError("LLM engine does not expose Together client/chat_model for streaming")

    messages = _build_llm_messages(question=question, context=context, history=history, target_lang=target_lang)

    try:
        stream = await llm.client.chat.completions.create(
            model=llm.chat_model,
            messages=messages,
            max_tokens=200,
            temperature=0.1,
            stop=["<|eot_id|>", "<|ref_id|>"],
            stream=True,
        )
    except Exception as exc:
        raise RuntimeError(f"LLM streaming request failed: {exc}") from exc

    if not hasattr(stream, "__aiter__"):
        raise RuntimeError("LLM streaming response is not async-iterable")

    async for event in stream:
        try:
            delta = event.choices[0].delta
            token = getattr(delta, "content", None)
        except Exception:
            token = None
        if token:
            yield token


def _iter_text_chunks(*, token_iter: AsyncIterator[str], max_words: int = 18) -> AsyncIterator[str]:
    async def _gen() -> AsyncIterator[str]:
        buf = ""
        words = 0

        sentence_end = re.compile(r"[.!?。！？]\s$")

        async for tok in token_iter:
            buf += tok

            tok_words = re.findall(r"\S+", tok)
            if tok_words:
                words += len(tok_words)

            if words >= max_words or sentence_end.search(buf):
                chunk = buf.strip()
                if chunk:
                    yield chunk
                buf = ""
                words = 0

        tail = buf.strip()
        if tail:
            yield tail

    return _gen()


async def _tts_bytes_for_chunk(*, text: str, target_lang: str) -> tuple[bytes, str]:
    if target_lang.startswith("ar"):
        audio_bytes = await _synthesize_edge_mp3_bytes(text=text, voice="ar-IQ-BasselNeural")
        return audio_bytes, "audio/mpeg"

    audio_bytes = await run_in_threadpool(_synthesize_together_wav_bytes, text=text, language=target_lang)
    return audio_bytes, "audio/wav"


# =========================
# Together client (unchanged)
# =========================
def _get_sync_together_client():
    if not settings.TOGETHER_API_KEY:
        raise HTTPException(status_code=500, detail="Missing TOGETHER_API_KEY")

    try:
        from together import Together
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Together SDK is not installed. Install package 'together'.",
        ) from exc

    return Together(api_key=settings.TOGETHER_API_KEY)


# =========================
# Arabic TTS (Edge) – unchanged behavior
# =========================
async def _synthesize_edge_mp3_bytes(*, text: str, voice: str) -> bytes:
    try:
        import edge_tts
    except Exception as exc:
        raise RuntimeError("edge-tts is not installed. Install package 'edge-tts'.") from exc

    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            tmp_path = tmp.name

        communicate = edge_tts.Communicate(text=text, voice=voice)
        await communicate.save(tmp_path)

        with open(tmp_path, "rb") as f:
            return f.read()

    finally:
        if tmp_path:
            try:
                os.remove(tmp_path)
            except OSError:
                pass


# =========================
# Non-Arabic TTS (Together) – unchanged behavior
# =========================
def _synthesize_together_wav_bytes(*, text: str, language: str) -> bytes:
    client = _get_sync_together_client()

    response = client.audio.speech.create(
        model="cartesia/sonic",
        input=text,
        voice="indian lady",
        language=language,
        stream=False,
    )

    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name

        response.stream_to_file(tmp_path)

        with open(tmp_path, "rb") as f:
            return f.read()

    finally:
        if tmp_path:
            try:
                os.remove(tmp_path)
            except OSError:
                pass


# =========================
# Main API
# =========================
@router.post("/api/voice-chat")
async def voice_chat(request: ChatRequest):
    session_id = request.session_id or str(uuid.uuid4())
    target_lang = _normalize_lang(request.language or request.target_language)

    # -------- RAG + LLM --------
    history = await memory.get_history(session_id)

    search_query = await llm.rewrite_query(request.message, history)
    context = await rag.query(search_query)

    bot_text = await llm.chat(
        request.message,
        context,
        history,
        target_lang,
    )

    # -------- Save memory asynchronously --------
    asyncio.create_task(memory.add(session_id, "user", request.message))
    asyncio.create_task(memory.add(session_id, "assistant", bot_text))

    # -------- TTS --------
    try:
        if target_lang.startswith("ar"):
            audio_bytes = await _synthesize_edge_mp3_bytes(
                text=bot_text,
                voice="ar-IQ-BasselNeural",
            )
            audio_mime = "audio/mpeg"

        else:
            audio_bytes = await run_in_threadpool(
                _synthesize_together_wav_bytes,
                text=bot_text,
                language=target_lang,
            )
            audio_mime = "audio/wav"

    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"TTS generation failed: {exc}") from exc

    # -------- Encode (unchanged contract) --------
    audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")

    return {
        "session_id": session_id,
        "language": target_lang,
        "text": bot_text,
        "audio_base64": audio_b64,
        "audio_mime": audio_mime,
    }


@router.post("/api/voice-chat/stream")
async def voice_chat_stream(request: Request, payload: ChatRequest):
    session_id = payload.session_id or str(uuid.uuid4())
    target_lang = _normalize_lang(payload.language or payload.target_language)

    history = await memory.get_history(session_id)
    search_query = await llm.rewrite_query(payload.message, history)
    context = await rag.query(search_query)

    asyncio.create_task(memory.add(session_id, "user", payload.message))

    async def event_stream() -> AsyncIterator[bytes]:
        seq = 0
        full_text_parts: list[str] = []

        yield (json.dumps({
            "event": "meta",
            "session_id": session_id,
            "language": target_lang,
        }) + "\n").encode("utf-8")

        try:
            token_iter = _iter_llm_text(
                question=payload.message,
                context=context,
                history=history,
                target_lang=target_lang,
            )
            chunk_iter = _iter_text_chunks(token_iter=token_iter, max_words=18)

            async for chunk_text in chunk_iter:
                if await request.is_disconnected():
                    break

                seq += 1
                full_text_parts.append(chunk_text)

                try:
                    audio_bytes, audio_mime = await _tts_bytes_for_chunk(text=chunk_text, target_lang=target_lang)
                except RuntimeError as exc:
                    yield (json.dumps({
                        "event": "error",
                        "seq": seq,
                        "stage": "tts",
                        "detail": str(exc),
                    }) + "\n").encode("utf-8")
                    break
                except Exception as exc:
                    yield (json.dumps({
                        "event": "error",
                        "seq": seq,
                        "stage": "tts",
                        "detail": f"TTS generation failed: {exc}",
                    }) + "\n").encode("utf-8")
                    break

                audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")
                yield (json.dumps({
                    "event": "chunk",
                    "seq": seq,
                    "text": chunk_text,
                    "audio_base64": audio_b64,
                    "audio_mime": audio_mime,
                }) + "\n").encode("utf-8")

        except Exception as exc:
            yield (json.dumps({
                "event": "error",
                "stage": "llm",
                "detail": str(exc),
            }) + "\n").encode("utf-8")

        finally:
            final_text = " ".join([t.strip() for t in full_text_parts if t.strip()]).strip()
            if final_text:
                asyncio.create_task(memory.add(session_id, "assistant", final_text))

            yield (json.dumps({
                "event": "done",
                "session_id": session_id,
                "language": target_lang,
                "text": final_text,
            }) + "\n").encode("utf-8")

    return StreamingResponse(event_stream(), media_type="application/x-ndjson")


