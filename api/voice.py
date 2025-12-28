from __future__ import annotations

import asyncio
import base64
import os
import tempfile
import uuid

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from api.chat import llm, memory, rag
from core.config import settings


router = APIRouter(tags=["voice"])


class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None
    language: str | None = None
    target_language: str | None = None


def _get_sync_together_client():
    if not settings.TOGETHER_API_KEY:
        raise HTTPException(status_code=500, detail="Missing TOGETHER_API_KEY")

    try:
        from together import Together
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail="Together SDK is not installed. Install package 'together'.") from exc

    return Together(api_key=settings.TOGETHER_API_KEY)


async def _synthesize_edge_mp3_bytes(*, text: str, voice: str) -> bytes:
    try:
        import edge_tts
    except Exception as exc:  # pragma: no cover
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


@router.post("/api/voice-chat")
async def voice_chat(request: ChatRequest):
    session_id = request.session_id or str(uuid.uuid4())
    target_lang = (request.language or request.target_language or "en").strip() or "en"

    history = await memory.get_history(session_id)
    search_query = await llm.rewrite_query(request.message, history)
    context = await rag.query(search_query)
    bot_text = await llm.chat(request.message, context, history, target_lang)

    asyncio.create_task(memory.add(session_id, "user", request.message))
    asyncio.create_task(memory.add(session_id, "assistant", bot_text))

    audio_bytes: bytes
    audio_mime: str

    if target_lang.lower().startswith("ar"):
        try:
            audio_bytes = await _synthesize_edge_mp3_bytes(text=bot_text, voice="ar-IQ-BasselNeural")
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Edge TTS generation failed: {exc}") from exc

        audio_mime = "audio/mpeg"
    else:
        try:
            audio_bytes = await run_in_threadpool(_synthesize_together_wav_bytes, text=bot_text, language=target_lang)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"TTS generation failed: {exc}") from exc

        audio_mime = "audio/wav"

    audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")

    return {
        "session_id": session_id,
        "language": target_lang,
        "text": bot_text,
        "audio_base64": audio_b64,
        "audio_mime": audio_mime,
    }


