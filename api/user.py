from fastapi import APIRouter, Depends

from dependencies.auth import require_roles
from models.user import Role, User


router = APIRouter(prefix="/user", tags=["user"])


@router.get("/profile")
async def user_profile(current_user: User = Depends(require_roles(Role.USER, Role.ADMIN))):
    return {
        "id": str(current_user.id),
        "email": current_user.email,
        "role": current_user.role.value,
        "is_active": current_user.is_active,
    }
