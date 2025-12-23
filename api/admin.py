from fastapi import APIRouter, Depends

from dependencies.auth import require_roles
from models.user import Role, User


router = APIRouter(prefix="/admin", tags=["admin"])


@router.get("/dashboard")
async def admin_dashboard(current_user: User = Depends(require_roles(Role.ADMIN))):
    return {"message": "Welcome to the admin dashboard", "user_id": str(current_user.id)}
