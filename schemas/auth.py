from pydantic import BaseModel, EmailStr, Field
from models.user import Role


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    role: str
    session_id: str


class BootstrapUserUpsertRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)
    role: Role
    is_active: bool = True


class BootstrapUserUpsertResponse(BaseModel):
    id: int
    email: EmailStr
    role: Role
    is_active: bool
