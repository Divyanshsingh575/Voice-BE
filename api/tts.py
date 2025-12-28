from __future__ import annotations

import os
import tempfile

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.responses import Response

from core.config import settings


router = APIRouter(prefix="/api", tags=["tts"])


class TTSRequest(BaseModel):
    input: str = Field(..., min_length=1)
    language: str | None = None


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


def _synthesize_wav_bytes(*, text: str, language: str) -> bytes:
    if not settings.TOGETHER_API_KEY:
        raise RuntimeError("Missing TOGETHER_API_KEY")

    try:
        from together import Together
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("Together SDK is not installed. Install package 'together'.") from exc

    client = Together(api_key=settings.TOGETHER_API_KEY)

    # Keep defaults aligned with the user's working tt.py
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


@router.post("/tts")
async def tts(payload: TTSRequest) -> Response:
    text = payload.input.strip()
    if not text:
        raise HTTPException(status_code=400, detail="`input` is required")

    language = (payload.language or "en").strip() or "en"

    if language.lower().startswith("ar"):
        try:
            mp3_bytes = await _synthesize_edge_mp3_bytes(text=text, voice="ar-IQ-BasselNeural")
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Edge TTS generation failed: {exc}") from exc

        return Response(content=mp3_bytes, media_type="audio/mpeg")

    try:
        wav_bytes = await run_in_threadpool(_synthesize_wav_bytes, text=text, language=language)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"TTS generation failed: {exc}") from exc

    return Response(content=wav_bytes, media_type="audio/wav")
