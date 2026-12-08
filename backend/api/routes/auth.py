"""
backend/api/routes/auth.py
──────────────────────────
Authentication endpoints:
- POST /api/v1/auth/login
- POST /api/v1/auth/register
- GET  /api/v1/auth/me
"""

import logging
from typing import Any, Dict

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from api.core.config import get_settings
from api.core.exceptions import AuthenticationError
from api.core.security import get_current_user
from api.dependencies.db import get_db
from api.models.user import User
from api.schemas.auth import LoginRequest, RegisterRequest, TokenResponse, UserProfile
from api.services.auth import authenticate_user, register_user

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/auth", tags=["Authentication"])


def _to_profile(user: User) -> UserProfile:
    return UserProfile(
        id=user.id,
        email=user.email,
        username=user.username,
        full_name=user.full_name,
        role=user.role,  # type: ignore[arg-type]
        is_active=user.is_active,
    )


@router.post(
    "/login",
    response_model=TokenResponse,
    status_code=status.HTTP_200_OK,
    summary="Authenticate user and issue JWT",
)
async def login(
    payload: LoginRequest,
    db: Session = Depends(get_db),
) -> TokenResponse:
    """Authenticate with email/username and password to receive a Bearer JWT."""
    identifier = payload.resolved_identifier()
    if not identifier:
        raise AuthenticationError("Email or username is required.")

    token, user = authenticate_user(db, identifier=identifier, password=payload.password)
    settings = get_settings()
    return TokenResponse(
        access_token=token,
        token_type="bearer",
        expires_in=settings.JWT_EXPIRE_MINUTES * 60,
        user=_to_profile(user),
    )


@router.post(
    "/register",
    response_model=TokenResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new user account",
)
async def register(
    payload: RegisterRequest,
    db: Session = Depends(get_db),
) -> TokenResponse:
    """Register a new GRID_OPERATOR or ENERGY_PLANNER account."""
    token, user = register_user(
        db,
        email=payload.email,
        username=payload.username,
        full_name=payload.full_name,
        password=payload.password,
        role=payload.role,
    )
    settings = get_settings()
    return TokenResponse(
        access_token=token,
        token_type="bearer",
        expires_in=settings.JWT_EXPIRE_MINUTES * 60,
        user=_to_profile(user),
    )


@router.get(
    "/me",
    response_model=UserProfile,
    status_code=status.HTTP_200_OK,
    summary="Get current authenticated user",
)
async def get_me(
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> UserProfile:
    """Return the authenticated user's profile."""
    user = db.query(User).filter(User.id == int(current_user["sub"])).first()
    if user is None:
        raise AuthenticationError("User no longer exists.")
    return _to_profile(user)
