from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from core.config import settings
from core.security import create_access_token, create_refresh_token, hash_password, verify_password
from database.session import get_async_session
from models.user import User
from models.user_session import UserSession
from schemas.auth import (
    BootstrapUserUpsertRequest,
    BootstrapUserUpsertResponse,
    LoginRequest,
    TokenResponse,
)


router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/login", response_model=TokenResponse)
async def login(
    payload: LoginRequest,
    request: Request,
    session: AsyncSession = Depends(get_async_session),
) -> TokenResponse:
    result = await session.execute(select(User).where(User.email == payload.email))
    user = result.scalar_one_or_none()

    if user is None or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
        )

    if not verify_password(payload.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
        )

    access_token = create_access_token(user_id=user.id, role=user.role.value)
    refresh_token = create_refresh_token(user_id=user.id, role=user.role.value)

    expires_at = datetime.now(timezone.utc) + timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)

    user_session = UserSession(
        user_id=user.id,
        expires_at=expires_at,
        ip_address=request.client.host if request.client else None,
        user_agent=request.headers.get("user-agent"),
    )
    session.add(user_session)
    await session.commit()
    await session.refresh(user_session)

    return TokenResponse(
        access_token=access_token,
        refresh_token=refresh_token,
        role=user.role.value,
        session_id=str(user_session.id),
    )


@router.post("/register", response_model=BootstrapUserUpsertResponse)
async def register_user(
    payload: BootstrapUserUpsertRequest,
    x_bootstrap_token: str | None = Header(default=None, alias="X-Bootstrap-Token"),
    session: AsyncSession = Depends(get_async_session),
) -> BootstrapUserUpsertResponse:
    if x_bootstrap_token != settings.BOOTSTRAP_TOKEN:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid bootstrap token",
        )

    result = await session.execute(select(User).where(User.email == payload.email))
    user = result.scalar_one_or_none()

    if user is None:
        user = User(
            email=payload.email,
            password_hash=hash_password(payload.password),
            role=payload.role,
            is_active=payload.is_active,
        )
        session.add(user)
    else:
        user.password_hash = hash_password(payload.password)
        user.role = payload.role
        user.is_active = payload.is_active

    await session.commit()
    await session.refresh(user)

    return BootstrapUserUpsertResponse(
        id=user.id,
        email=user.email,
        role=user.role,
        is_active=user.is_active,
    )
