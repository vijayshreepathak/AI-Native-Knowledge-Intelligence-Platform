"""Clerk JWT authentication middleware."""

from typing import Annotated, Optional

import httpx
import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from app.config import get_settings

security = HTTPBearer(auto_error=False)

_jwks_cache: dict | None = None


class CurrentUser(BaseModel):
    user_id: str
    email: Optional[str] = None
    name: Optional[str] = None


async def _get_jwks() -> dict:
    global _jwks_cache
    if _jwks_cache is not None:
        return _jwks_cache

    settings = get_settings()
    if not settings.clerk_secret_key:
        return {"keys": []}

    async with httpx.AsyncClient() as client:
        resp = await client.get(
            "https://api.clerk.com/v1/jwks",
            headers={"Authorization": f"Bearer {settings.clerk_secret_key}"},
        )
        if resp.status_code == 200:
            _jwks_cache = resp.json()
            return _jwks_cache
    return {"keys": []}


async def get_current_user(
    credentials: Annotated[Optional[HTTPAuthorizationCredentials], Depends(security)],
) -> Optional[CurrentUser]:
    if credentials is None:
        return None

    settings = get_settings()
    token = credentials.credentials

    if not settings.clerk_secret_key:
        try:
            payload = jwt.decode(token, options={"verify_signature": False})
            return CurrentUser(
                user_id=payload.get("sub", "anonymous"),
                email=payload.get("email"),
                name=payload.get("name"),
            )
        except jwt.PyJWTError:
            return None

    try:
        jwks = await _get_jwks()
        header = jwt.get_unverified_header(token)
        kid = header.get("kid")
        key = next((k for k in jwks.get("keys", []) if k.get("kid") == kid), None)
        if key is None:
            return None

        public_key = jwt.algorithms.RSAAlgorithm.from_jwk(key)
        payload = jwt.decode(
            token,
            public_key,
            algorithms=["RS256"],
            options={"verify_aud": False},
        )
        return CurrentUser(
            user_id=payload.get("sub", ""),
            email=payload.get("email"),
            name=payload.get("name"),
        )
    except jwt.PyJWTError:
        return None


async def require_user(
    user: Annotated[Optional[CurrentUser], Depends(get_current_user)],
) -> CurrentUser:
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
        )
    return user
