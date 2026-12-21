"""Account bootstrap, login, logout, and administrator-managed advisor accounts."""

from __future__ import annotations

import hmac
from datetime import datetime, timezone
import os

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from app.core.auth import create_session, get_current_user, hash_password, require_roles, token_digest, verify_password
from app.core.config import get_settings
from app.db.database import session_scope
from app.db.models import LoginSession, User
from app.schemas.platform import BootstrapRequest, LoginRequest, SessionResponse, UserCreateRequest, UserResponse

router = APIRouter(prefix="/api/v1/auth", tags=["authentication"])


def _account_response(user: User) -> SessionResponse:
    settings = get_settings()
    token, expires_at = create_session(user.id, settings.session_ttl_hours)
    return SessionResponse(access_token=token, expires_at=expires_at.isoformat(), user=UserResponse(id=user.id, username=user.username, role=user.role))


@router.post("/bootstrap", response_model=SessionResponse, status_code=201)
async def bootstrap_admin(body: BootstrapRequest, request: Request) -> SessionResponse:
    expected = os.getenv("BOOTSTRAP_ADMIN_TOKEN", "")
    if not expected or not hmac.compare_digest(body.bootstrap_token, expected):
        raise HTTPException(status_code=403, detail="Administrator bootstrap is not enabled or the token is invalid.")
    try:
        with session_scope() as session, session.begin():
            if session.scalar(select(User.id).limit(1)) is not None:
                raise HTTPException(status_code=409, detail="Initial administrator already exists.")
            user = User(username=body.username, password_hash=hash_password(body.password), role="administrator", active=True)
            session.add(user)
            session.flush()
    except IntegrityError as exc:
        raise HTTPException(status_code=409, detail="Username is already registered.") from exc
    return _account_response(user)


@router.post("/login", response_model=SessionResponse)
async def login(body: LoginRequest, request: Request) -> SessionResponse:
    with session_scope() as session:
        user = session.scalar(select(User).where(func.lower(User.username) == body.username.lower()))
        if user is None or not user.active or not verify_password(user.password_hash, body.password):
            raise HTTPException(status_code=401, detail="Username or password is incorrect.", headers={"WWW-Authenticate": "Bearer"})
        # Detach values before closing the session.
        user_data = UserResponse(id=user.id, username=user.username, role=user.role)
    settings = get_settings()
    token, expires_at = create_session(user_data.id, settings.session_ttl_hours)
    return SessionResponse(access_token=token, expires_at=expires_at.isoformat(), user=user_data)


@router.post("/logout", status_code=204)
async def logout(request: Request, user: dict = Depends(get_current_user)) -> None:
    token = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
    if token:
        with session_scope() as session:
            auth_session = session.get(LoginSession, token_digest(token))
            if auth_session and auth_session.revoked_at is None:
                auth_session.revoked_at = datetime.now(timezone.utc)
                session.commit()


@router.get("/me", response_model=UserResponse)
async def me(user: dict = Depends(get_current_user)) -> UserResponse:
    return UserResponse(**user)


@router.post("/users", response_model=UserResponse, status_code=201)
async def create_advisor(body: UserCreateRequest, user: dict = Depends(require_roles("administrator"))) -> UserResponse:
    try:
        with session_scope() as session, session.begin():
            account = User(username=body.username, password_hash=hash_password(body.password), role="advisor", active=True)
            session.add(account)
            session.flush()
            result = UserResponse(id=account.id, username=account.username, role=account.role)
            return result
    except IntegrityError as exc:
        raise HTTPException(status_code=409, detail="Username is already registered.") from exc
