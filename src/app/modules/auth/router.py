"""Authentication endpoints (OAuth2 password flow + rotation + revocation)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request
from fastapi.security import OAuth2PasswordRequestForm

from src.app.core.exceptions import UnauthorizedError
from src.app.modules.auth.schemas import TokenResponse
from src.app.modules.users import service as users_service
from src.app.modules.users.models import UserModel
from src.app.modules.users.schemas import UserPublic
from src.app.shared.deps import CurrentUser, SessionDep, oauth2_scheme, rate_limit

router = APIRouter(tags=["authentication"])


def _orig_iat(payload: dict[str, Any]) -> int:
    """First-login timestamp of the session chain (legacy tokens: their ``iat``)."""

    for claim in ("orig_iat", "iat"):
        try:
            return int(payload[claim])
        except (KeyError, TypeError, ValueError):
            continue
    raise UnauthorizedError("Could not validate credentials")


def _token_response(request: Request, user: UserModel, *, orig_iat: int) -> TokenResponse:
    settings = request.app.state.settings
    token = request.app.state.container.token_service.create_access_token(
        user.id,
        role=user.role,
        token_version=user.token_version,
        orig_iat=orig_iat,
    )
    return TokenResponse(
        access_token=token,
        token_type="bearer",
        expires_in=settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        role=user.role,
        user_id=user.id,
        email=user.email,
    )


@router.post("/token", response_model=TokenResponse, summary="Exchange credentials for a JWT")
async def login_for_access_token(
    request: Request,
    session: SessionDep,
    form_data: OAuth2PasswordRequestForm = Depends(),
    _: None = Depends(rate_limit("auth", limit=10, window_seconds=60)),
) -> TokenResponse:
    user = await users_service.authenticate(session, form_data.username, form_data.password)
    # A fresh login starts a new session chain: orig_iat is "now", and the token
    # carries the account's current generation so a post-logout token cannot be
    # minted from a stale row.
    now = int(datetime.now(UTC).timestamp())
    return _token_response(request, user, orig_iat=now)


@router.post("/auth/refresh", response_model=TokenResponse, summary="Rotate the access token")
async def refresh_token(
    request: Request,
    user: CurrentUser,
    token: Annotated[str, Depends(oauth2_scheme)],
) -> TokenResponse:
    settings = request.app.state.settings
    payload = request.app.state.container.token_service.decode_token(token)
    orig_iat = _orig_iat(payload)
    now = int(datetime.now(UTC).timestamp())
    lifetime = settings.REFRESH_TOKEN_EXPIRE_MINUTES * 60
    if now - orig_iat > lifetime:
        # Absolute session ceiling: refreshing must never extend a session past
        # this point, otherwise one leaked token can be renewed forever.
        raise UnauthorizedError(
            "会话已超过绝对有效期，请重新登录",
            details={
                "orig_iat": orig_iat,
                "max_session_seconds": lifetime,
                "reason": "absolute_session_lifetime_exceeded",
            },
        )
    # Inherit both the original login time and the current generation, so
    # refreshing never resets the clock and never outlives a logout.
    return _token_response(request, user, orig_iat=orig_iat)


@router.post("/auth/logout", summary="Revoke every access token of this account")
async def logout(user: CurrentUser, session: SessionDep) -> dict[str, object]:
    """Atomic server-side revocation (increments ``users.token_version``).

    Every JWT issued before this call - including one an attacker already
    copied - stops authenticating immediately, and cannot be refreshed either.
    """

    version = await users_service.revoke_sessions(session, user)
    return {"message": "已退出登录", "token_version": version}


@router.get("/auth/me", response_model=UserPublic, summary="Current authenticated user")
async def read_me(user: CurrentUser) -> UserPublic:
    return UserPublic.model_validate(user)


__all__ = ["router"]
