from datetime import datetime, timezone
import os
import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, status, UploadFile, File
from sqlalchemy import desc, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from dependencies.auth import require_roles
from models.document import Document
from models.user import Role, User
from models.user_session import UserSession
from models.chat_message import ChatMessage
from models.chat_conversation import ChatConversation
from database.session import get_async_session


router = APIRouter(prefix="/admin", tags=["admin"])


@router.get("/dashboard")
async def admin_dashboard(current_user: User = Depends(require_roles(Role.ADMIN))):
    return {"message": "Welcome to the admin dashboard", "user_id": str(current_user.id)}


@router.get("/user-count")
async def get_user_count(
    current_user: User = Depends(require_roles(Role.ADMIN)),
    session: AsyncSession = Depends(get_async_session),
):
    stmt = select(func.count(User.id)).where(User.role == Role.USER)
    result = await session.execute(stmt)
    return {"count": result.scalar_one()}


@router.get("/users")
async def list_users(
    limit: int = Query(default=200, ge=1, le=2000),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(require_roles(Role.ADMIN)),
    session: AsyncSession = Depends(get_async_session),
):
    count_stmt = select(func.count(User.id)).where(User.role == Role.USER)
    count_result = await session.execute(count_stmt)
    total = count_result.scalar_one()

    stmt = (
        select(User)
        .where(User.role == Role.USER)
        .order_by(User.id)
        .offset(offset)
        .limit(limit)
    )
    result = await session.execute(stmt)
    users = result.scalars().all()

    return {
        "count": total,
        "users": [
            {
                "id": str(u.id),
                "email": u.email,
                "role": u.role.value,
                "is_active": u.is_active,
                "created_at": u.created_at,
                "updated_at": u.updated_at,
            }
            for u in users
        ],
    }


@router.get("/documents")
async def list_documents(
    limit: int = Query(default=200, ge=1, le=2000),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(require_roles(Role.ADMIN)),
    session: AsyncSession = Depends(get_async_session),
):
    count_stmt = select(func.count(Document.id))
    count_result = await session.execute(count_stmt)
    total = count_result.scalar_one()

    stmt = select(Document).order_by(desc(Document.created_at)).offset(offset).limit(limit)
    result = await session.execute(stmt)
    docs = result.scalars().all()

    return {
        "count": total,
        "documents": [
            {
                "id": d.id,
                "original_filename": d.original_filename,
                "stored_filename": d.stored_filename,
                "path": d.path,
                "content_type": d.content_type,
                "size_bytes": d.size_bytes,
                "created_at": d.created_at,
                "updated_at": d.updated_at,
            }
            for d in docs
        ],
    }


@router.get("/documents/count")
async def get_documents_count(
    current_user: User = Depends(require_roles(Role.ADMIN)),
    session: AsyncSession = Depends(get_async_session),
):
    stmt = select(func.count(Document.id))
    result = await session.execute(stmt)
    return {"count": result.scalar_one()}


@router.post("/documents")
async def upload_document(
    file: UploadFile = File(...),
    current_user: User = Depends(require_roles(Role.ADMIN)),
    session: AsyncSession = Depends(get_async_session),
):
    original_name = file.filename or ""
    _, ext = os.path.splitext(original_name)
    ext = ext.lower()
    allowed = {".pdf", ".txt", ".doc", ".docx"}
    if ext not in allowed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported file type",
        )

    uploads_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "uploads"))
    os.makedirs(uploads_dir, exist_ok=True)

    stored_filename = f"{uuid.uuid4().hex}{ext}"
    path = os.path.join(uploads_dir, stored_filename)

    try:
        size_bytes = 0
        with open(path, "wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                size_bytes += len(chunk)
    finally:
        await file.close()

    doc = Document(
        original_filename=original_name,
        stored_filename=stored_filename,
        path=path,
        content_type=file.content_type,
        size_bytes=size_bytes,
    )
    session.add(doc)
    await session.commit()
    await session.refresh(doc)

    return {
        "id": doc.id,
        "original_filename": doc.original_filename,
        "stored_filename": doc.stored_filename,
        "path": doc.path,
        "content_type": doc.content_type,
        "size_bytes": doc.size_bytes,
        "created_at": doc.created_at,
        "updated_at": doc.updated_at,
    }


@router.put("/documents/{document_id}")
async def update_document(
    document_id: int,
    file: UploadFile = File(...),
    current_user: User = Depends(require_roles(Role.ADMIN)),
    session: AsyncSession = Depends(get_async_session),
):
    doc_result = await session.execute(select(Document).where(Document.id == document_id))
    doc = doc_result.scalar_one_or_none()
    if doc is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")

    original_name = file.filename or ""
    _, ext = os.path.splitext(original_name)
    ext = ext.lower()
    allowed = {".pdf", ".txt", ".doc", ".docx"}
    if ext not in allowed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported file type",
        )

    uploads_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "uploads"))
    os.makedirs(uploads_dir, exist_ok=True)

    new_stored_filename = f"{uuid.uuid4().hex}{ext}"
    new_path = os.path.join(uploads_dir, new_stored_filename)

    old_path = doc.path

    try:
        size_bytes = 0
        with open(new_path, "wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                size_bytes += len(chunk)
    except Exception:
        if os.path.exists(new_path):
            try:
                os.remove(new_path)
            except OSError:
                pass
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to save uploaded file",
        )
    finally:
        await file.close()

    doc.original_filename = original_name
    doc.stored_filename = new_stored_filename
    doc.path = new_path
    doc.content_type = file.content_type
    doc.size_bytes = size_bytes

    try:
        await session.commit()
        await session.refresh(doc)
    except Exception:
        await session.rollback()
        if os.path.exists(new_path):
            try:
                os.remove(new_path)
            except OSError:
                pass
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to update document",
        )

    if old_path and old_path != new_path and os.path.exists(old_path):
        try:
            os.remove(old_path)
        except OSError:
            pass

    return {
        "id": doc.id,
        "original_filename": doc.original_filename,
        "stored_filename": doc.stored_filename,
        "path": doc.path,
        "content_type": doc.content_type,
        "size_bytes": doc.size_bytes,
        "created_at": doc.created_at,
        "updated_at": doc.updated_at,
    }


@router.delete("/documents/{document_id}")
async def delete_document(
    document_id: int,
    current_user: User = Depends(require_roles(Role.ADMIN)),
    session: AsyncSession = Depends(get_async_session),
):
    doc_result = await session.execute(select(Document).where(Document.id == document_id))
    doc = doc_result.scalar_one_or_none()
    if doc is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")

    path = doc.path
    await session.delete(doc)
    await session.commit()

    if path and os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass

    return {"status": "deleted", "id": document_id}


@router.get("/active-users")
async def list_active_users(
    current_user: User = Depends(require_roles(Role.ADMIN)),
    session: AsyncSession = Depends(get_async_session),
):
    now = datetime.now(timezone.utc)

    stmt = (
        select(
            User.id,
            User.email,
            func.max(UserSession.created_at).label("last_login_at"),
        )
        .join(UserSession, UserSession.user_id == User.id)
        .where(User.role == Role.USER)
        .where(UserSession.ended_at.is_(None))
        .where(UserSession.expires_at.is_not(None))
        .where(UserSession.expires_at > now)
        .group_by(User.id, User.email)
        .order_by(desc(func.max(UserSession.created_at)))
    )

    result = await session.execute(stmt)
    rows = result.all()
    return {
        "count": len(rows),
        "users": [
            {
                "id": user_id,
                "email": email,
                "last_login_at": last_login_at,
            }
            for (user_id, email, last_login_at) in rows
        ],
    }


@router.get("/users/{user_id}/sessions")
async def get_user_sessions(
    user_id: int,
    current_user: User = Depends(require_roles(Role.ADMIN)),
    session: AsyncSession = Depends(get_async_session),
):
    user_result = await session.execute(select(User).where(User.id == user_id))
    target_user = user_result.scalar_one_or_none()
    if target_user is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")

    stmt = (
        select(UserSession)
        .where(UserSession.user_id == user_id)
        .order_by(desc(UserSession.created_at))
    )
    result = await session.execute(stmt)
    sessions = result.scalars().all()
    return {
        "user": {"id": target_user.id, "email": target_user.email},
        "sessions": [
            {
                "session_id": str(s.id),
                "created_at": s.created_at,
                "expires_at": s.expires_at,
                "ended_at": s.ended_at,
                "ip_address": s.ip_address,
                "user_agent": s.user_agent,
            }
            for s in sessions
        ],
    }


@router.get("/users/{user_id}/chats")
async def get_user_chats(
    user_id: int,
    limit: int = Query(default=200, ge=1, le=2000),
    current_user: User = Depends(require_roles(Role.ADMIN)),
    session: AsyncSession = Depends(get_async_session),
):
    user_result = await session.execute(select(User).where(User.id == user_id))
    target_user = user_result.scalar_one_or_none()
    if target_user is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")

    stmt = (
        select(ChatMessage, UserSession)
        .join(UserSession, UserSession.id == ChatMessage.session_id)
        .where(UserSession.user_id == user_id)
        .order_by(desc(ChatMessage.created_at))
        .limit(limit)
    )
    result = await session.execute(stmt)
    rows = result.all()

    return {
        "user": {"id": target_user.id, "email": target_user.email},
        "limit": limit,
        "messages": [
            {
                "message_id": msg.id,
                "session_id": str(sess.id),
                "role": msg.role,
                "content": msg.content,
                "created_at": msg.created_at,
            }
            for (msg, sess) in rows
        ],
    }


@router.get("/users/{user_id}/conversations")
async def get_user_conversations(
    user_id: int,
    limit: int = Query(default=200, ge=1, le=2000),
    current_user: User = Depends(require_roles(Role.ADMIN)),
    session: AsyncSession = Depends(get_async_session),
):
    user_result = await session.execute(select(User).where(User.id == user_id))
    target_user = user_result.scalar_one_or_none()
    if target_user is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")

    stmt = (
        select(ChatConversation)
        .where(ChatConversation.user_id == user_id)
        .order_by(desc(ChatConversation.created_at))
        .limit(limit)
    )
    result = await session.execute(stmt)
    conversations = result.scalars().all()

    return {
        "user": {"id": target_user.id, "email": target_user.email},
        "limit": limit,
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
