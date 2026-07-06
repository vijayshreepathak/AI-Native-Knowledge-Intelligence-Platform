"""Role-based access control."""

from enum import Enum
from typing import Annotated, Optional

from fastapi import Depends, HTTPException, status

from app.core.auth import CurrentUser, get_current_user
from app.config import get_settings


class Role(str, Enum):
    USER = "user"
    ADMIN = "admin"
    SERVICE = "service"


def _admin_user_ids() -> set[str]:
    settings = get_settings()
    raw = getattr(settings, "admin_user_ids", "") or ""
    return {uid.strip() for uid in raw.split(",") if uid.strip()}


async def require_admin(
    user: Annotated[Optional[CurrentUser], Depends(get_current_user)],
) -> CurrentUser:
    if user is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required")

    settings = get_settings()
    if settings.environment == "development" and not settings.clerk_secret_key:
        return user

    if user.user_id not in _admin_user_ids():
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Admin access required")
    return user


async def require_auth_or_dev(
    user: Annotated[Optional[CurrentUser], Depends(get_current_user)],
) -> Optional[CurrentUser]:
    settings = get_settings()
    if settings.environment == "development":
        return user
    if user is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required")
    return user
