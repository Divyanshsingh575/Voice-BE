from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api import admin, auth, chat, user, voice, tts
from database.base import Base
from database.session import engine


app = FastAPI(title="Admin/User Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(admin.router)
app.include_router(user.router)
app.include_router(voice.router)
app.include_router(chat.router)
app.include_router(tts.router)



@app.on_event("startup")
async def on_startup() -> None:
    import models.user
    import models.user_session
    import models.chat_message
    import models.document
    import models.chat_conversation

    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
    except Exception as exc:
        try:
            import asyncpg

            if isinstance(exc, asyncpg.exceptions.InvalidCatalogNameError):
                raise RuntimeError(
                    "PostgreSQL database specified in DATABASE_URL does not exist. "
                    "Create the database (e.g. 'voiceai') or update DATABASE_URL in .env."
                ) from exc
        except Exception:
            pass
        raise
