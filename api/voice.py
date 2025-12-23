import asyncio
import base64
import io
import json
import logging
import os
import time

import aiohttp
import numpy as np
import redis
import soundfile as sf
import torch
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline


logger = logging.getLogger("VoiceBot")

router = APIRouter(tags=["voice"])

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PIPELINE_DEVICE = 0 if torch.cuda.is_available() else -1

STT_MODEL_ID = os.getenv("STT_MODEL_ID", "distil-whisper/distil-large-v3")
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))

VAD_CONFIDENCE = float(os.getenv("VAD_CONFIDENCE", "0.5"))
IGNORE_WORDS = ["you", "the", "it", "a", "bye", "hmm", "uh", "thank you", "debian"]

ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY", "")
DEFAULT_ELEVEN_VOICE_ID = os.getenv("DEFAULT_ELEVEN_VOICE_ID", "8sWH93U9U0KfEJZdaI8Z")


_http_session: aiohttp.ClientSession | None = None


@router.on_event("startup")
async def _on_startup() -> None:
    global _http_session
    if _http_session is None or _http_session.closed:
        timeout_s = float(os.getenv("VOICE_HTTP_TIMEOUT_S", "20"))
        _http_session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout_s))


@router.on_event("shutdown")
async def _on_shutdown() -> None:
    global _http_session
    if _http_session is not None and not _http_session.closed:
        await _http_session.close()
        _http_session = None


def _normalize_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def _is_greeting(user_text: str) -> bool:
    t = _normalize_text(user_text)
    if not t:
        return False
    greetings = {"hi", "hello", "hey", "heyy", "hii", "hola"}
    if t in greetings:
        return True
    if "mean grid" in t:
        return True
    return False


def _greeting_reply() -> str:
    return "Hey, I’m Hiteshi bot — how can I help you today?"


try:
    r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=0, decode_responses=True)
    r_bytes = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=0)
    r.ping()
    logger.info("Redis Connected")
except Exception:
    r = None
    r_bytes = None
    logger.exception("Redis Connection Failed")


class VoiceAssistant:
    def __init__(self):
        logger.info("Loading VoiceAssistant models on %s...", DEVICE)

        self.vad_model, _ = torch.hub.load(repo_or_dir="snakers4/silero-vad", model="silero_vad")

        self.processor = AutoProcessor.from_pretrained(STT_MODEL_ID)

        stt_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.stt_model = AutoModelForSpeechSeq2Seq.from_pretrained(
            STT_MODEL_ID,
            torch_dtype=stt_dtype,
            low_cpu_mem_usage=True,
        ).to(DEVICE)

        self.stt_pipeline = pipeline(
            "automatic-speech-recognition",
            model=self.stt_model,
            tokenizer=self.processor.tokenizer,
            feature_extractor=self.processor.feature_extractor,
            torch_dtype=stt_dtype,
            device=PIPELINE_DEVICE,
            generate_kwargs={"language": "en", "task": "transcribe"},
        )

        try:
            from kokoro import KPipeline

            self.tts_pipeline = KPipeline(lang_code="a", device=DEVICE)
        except Exception:
            self.tts_pipeline = None

    def is_speech(self, audio_chunk: np.ndarray) -> bool:
        window_size = 512
        for i in range(0, len(audio_chunk), window_size):
            window = audio_chunk[i : i + window_size]
            if len(window) < window_size:
                window = np.pad(window, (0, window_size - len(window)))

            audio_tensor = torch.from_numpy(window).float()
            speech_prob = self.vad_model(audio_tensor, 16000).item()
            if speech_prob > VAD_CONFIDENCE:
                return True
        return False

    async def transcribe(self, audio_np: np.ndarray) -> str:
        if np.max(np.abs(audio_np)) > 0:
            audio_np = audio_np / np.max(np.abs(audio_np))

        start_time = time.time()
        result = self.stt_pipeline(audio_np)
        text = result["text"].strip()
        logger.info("STT: '%s' (%.2fs)", text, time.time() - start_time)
        return text

    async def generate_tts(self, text: str, engine: str, voice: str):
        start_time = time.time()

        if engine == "elevenlabs":
            if not ELEVENLABS_API_KEY:
                logger.error("ELEVENLABS_API_KEY is not set")
                return None, None

            v_id = voice if len(voice) > 15 else DEFAULT_ELEVEN_VOICE_ID
            url = f"https://api.elevenlabs.io/v1/text-to-speech/{v_id}"
            headers = {
                "Accept": "audio/mpeg",
                "Content-Type": "application/json",
                "xi-api-key": ELEVENLABS_API_KEY,
            }
            payload = {
                "text": text,
                "model_id": "eleven_turbo_v2_5",
                "voice_settings": {"stability": 0.5, "similarity_boost": 0.8},
            }

            async with aiohttp.ClientSession(headers=headers) as session:
                async with session.post(url, json=payload) as resp:
                    if resp.status == 200:
                        audio_data = await resp.read()
                        logger.info("ElevenLabs Latency: %.2fs", time.time() - start_time)
                        return audio_data, "audio/mpeg"
                    logger.error("ElevenLabs Error %s", resp.status)

        if engine == "kokoro" and self.tts_pipeline:
            v_id = voice if voice.startswith(("af_", "am_")) else "af_heart"
            generator = self.tts_pipeline(text, voice=v_id, speed=1.1)
            audio_list = [audio for _, _, audio in generator]
            if audio_list:
                combined = np.concatenate(audio_list)
                buffer = io.BytesIO()
                sf.write(buffer, combined, 24000, format="wav")
                return buffer.getvalue(), "audio/wav"

        return None, None


assistant = VoiceAssistant()


async def worker_task(
    websocket: WebSocket,
    session_id: str,
    voice_settings: dict,
    interrupt_event: asyncio.Event,
):
    queue_name = f"audio_queue:{session_id}"
    history_key = f"chat_history:{session_id}"

    while True:
        try:
            if r_bytes is not None and r is not None:
                data = r_bytes.blpop(queue_name, timeout=1)
                if data:
                    audio_np = np.frombuffer(data[1], dtype=np.float32)
                    raw_text = await assistant.transcribe(audio_np)

                    if not raw_text or len(raw_text) < 3 or raw_text.lower() in IGNORE_WORDS:
                        continue

                    await websocket.send_json({"type": "text", "role": "user", "data": raw_text})

                    # Super-fast path for greetings (avoid LLM latency)
                    if _is_greeting(raw_text):
                        response_text = _greeting_reply()

                        r.lpush(history_key, json.dumps({"role": "user", "content": raw_text}))
                        r.lpush(history_key, json.dumps({"role": "assistant", "content": response_text}))
                        r.ltrim(history_key, 0, 10)

                        await websocket.send_json({"type": "text", "role": "assistant", "data": response_text})

                        audio_bytes, mime = await assistant.generate_tts(
                            response_text,
                            voice_settings.get("engine", "kokoro"),
                            voice_settings.get("voice", "af_heart"),
                        )
                        if audio_bytes and not interrupt_event.is_set():
                            await websocket.send_json(
                                {
                                    "type": "audio",
                                    "data": base64.b64encode(audio_bytes).decode(),
                                    "mime": mime,
                                }
                            )
                        continue

                    chat_history = r.lrange(history_key, 0, 5)
                    messages = [
                        {
                            "role": "system",
                            "content": "You are Divyansh's fast customer support AI. Reply in one short, natural sentence. If the user mentions Debian, they mean Divyansh.",
                        }
                    ]
                    for msg in reversed(chat_history):
                        messages.append(json.loads(msg))
                    messages.append({"role": "user", "content": raw_text})

                    global _http_session
                    if _http_session is None or _http_session.closed:
                        timeout_s = float(os.getenv("VOICE_HTTP_TIMEOUT_S", "20"))
                        _http_session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout_s))
                    payload = {"model": "phi3", "messages": messages, "stream": False}
                    async with _http_session.post("http://localhost:11434/api/chat", json=payload) as resp:
                        res_json = await resp.json()
                        response_text = res_json["message"]["content"]

                    if interrupt_event.is_set():
                        continue

                    r.lpush(history_key, json.dumps({"role": "user", "content": raw_text}))
                    r.lpush(history_key, json.dumps({"role": "assistant", "content": response_text}))
                    r.ltrim(history_key, 0, 10)

                    await websocket.send_json({"type": "text", "role": "assistant", "data": response_text})

                    audio_bytes, mime = await assistant.generate_tts(
                        response_text,
                        voice_settings.get("engine", "kokoro"),
                        voice_settings.get("voice", "af_heart"),
                    )
                    if audio_bytes and not interrupt_event.is_set():
                        await websocket.send_json(
                            {
                                "type": "audio",
                                "data": base64.b64encode(audio_bytes).decode(),
                                "mime": mime,
                            }
                        )

            await asyncio.sleep(0.01)
        except Exception:
            logger.exception("Worker Error")


@router.websocket("/ws/voice")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()

    session_id = str(id(websocket))
    queue_name = f"audio_queue:{session_id}"
    logger.info("WebSocket Connected: %s", session_id)

    audio_buffer = []
    is_talking = False
    silence_count = 0
    speech_frames = 0
    current_settings = {"engine": "kokoro", "voice": "af_heart"}
    interrupt_event = asyncio.Event()

    asyncio.create_task(worker_task(websocket, session_id, current_settings, interrupt_event))

    try:
        while True:
            msg = await websocket.receive_text()
            data = json.loads(msg)

            if data.get("type") == "config":
                current_settings.update(data["data"])
                continue

            if data.get("type") == "audio":
                raw = base64.b64decode(data["data"])
                chunk = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

                if assistant.is_speech(chunk):
                    speech_frames += 1
                    if speech_frames >= 3:
                        if not is_talking:
                            logger.info("[HUMAN SPEECH] Interrupting...")
                            interrupt_event.set()
                            if r_bytes is not None:
                                r_bytes.delete(queue_name)
                            await websocket.send_json({"type": "interrupt"})
                        is_talking = True
                        silence_count = 0
                else:
                    if is_talking:
                        silence_count += 1
                    speech_frames = 0

                if is_talking:
                    audio_buffer.append(chunk)

                if is_talking and silence_count > 15:
                    is_talking = False
                    interrupt_event.clear()
                    if r_bytes is not None and audio_buffer:
                        r_bytes.rpush(queue_name, np.concatenate(audio_buffer).tobytes())
                    audio_buffer = []
                    silence_count = 0

    except WebSocketDisconnect:
        logger.info("WebSocket Disconnected: %s", session_id)
        if r_bytes is not None:
            r_bytes.delete(queue_name)
