"""Password hashing and opaque, database-backed bearer sessions."""

from __future__ import annotations

import hashlib
import secrets
from datetime import datetime, timedelta, timezone

from argon2 import PasswordHasher
from argon2.exceptions import VerificationError, VerifyMismatchError
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select

from app.db.database import session_scope
from app.db.models import LoginSession, User

password_hasher = PasswordHasher()
bearer = HTTPBearer(auto_error=False)


def hash_password(password: str) -> str:
    return password_hasher.hash(password)


def verify_password(password_hash: str, password: str) -> bool:
    try:
        return password_hasher.verify(password_hash, password)
    except (VerifyMismatchError, VerificationError):
        return False


def token_digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def create_session(user_id: int, ttl_hours: int) -> tuple[str, datetime]:
    token = secrets.token_urlsafe(32)
    expires_at = datetime.now(timezone.utc) + timedelta(hours=ttl_hours)
    with session_scope() as session:
        session.add(LoginSession(token_hash=token_digest(token), user_id=user_id, expires_at=expires_at))
        session.commit()
    return token, expires_at


async def get_current_user(credentials: HTTPAuthorizationCredentials | None = Depends(bearer)) -> dict:
    unauthorized = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="A valid bearer session is required.",
        headers={"WWW-Authenticate": "Bearer"},
    )
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise unauthorized
    with session_scope() as session:
        auth_session = session.scalar(
            select(LoginSession).where(LoginSession.token_hash == token_digest(credentials.credentials))
        )
        if auth_session is None or auth_session.revoked_at is not None:
            raise unauthorized
        if auth_session.expires_at <= datetime.now(timezone.utc):
            auth_session.revoked_at = datetime.now(timezone.utc)
            session.commit()
            raise unauthorized
        user = session.get(User, auth_session.user_id)
        if user is None or not user.active:
            raise unauthorized
        return {"id": user.id, "username": user.username, "role": user.role}


def require_roles(*roles: str):
    async def dependency(user: dict = Depends(get_current_user)) -> dict:
        if user["role"] not in roles:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Your account does not have permission for this action.")
        return user

    return dependency
