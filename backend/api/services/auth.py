"""
backend/api/services/auth.py
────────────────────────────
Authentication service: user seeding, lookup, registration, and login.
"""

import logging
from typing import Optional, Tuple

from sqlalchemy import or_
from sqlalchemy.orm import Session

from api.core.config import get_settings
from api.core.exceptions import (
    AuthenticationError,
    AuthorizationError,
    ValidationError,
)
from api.core.security import (
    create_access_token,
    hash_password,
    verify_password,
)
from api.models.base import Base, get_engine, get_session_factory
from api.models.user import User

logger = logging.getLogger(__name__)

# Default seeded users for development/evaluation (created if missing)
DEFAULT_USERS = [
    {
        "email": "operator@energywise.io",
        "username": "operator",
        "full_name": "Grid Operator",
        "password": "Operator123!",
        "role": "GRID_OPERATOR",
    },
    {
        "email": "planner@energywise.io",
        "username": "planner",
        "full_name": "Energy Planner",
        "password": "Planner123!",
        "role": "ENERGY_PLANNER",
    },
    {
        "email": "admin@energywise.io",
        "username": "admin",
        "full_name": "System Administrator",
        "password": "Admin123!",
        "role": "ADMIN",
    },
]


def ensure_auth_tables_and_seed() -> None:
    """Create database tables if needed and seed default role accounts."""
    engine = get_engine()
    Base.metadata.create_all(bind=engine)

    SessionLocal = get_session_factory()
    db: Session = SessionLocal()
    try:
        for spec in DEFAULT_USERS:
            existing = (
                db.query(User)
                .filter(or_(User.email == spec["email"], User.username == spec["username"]))
                .first()
            )
            if existing is None:
                user = User(
                    email=spec["email"],
                    username=spec["username"],
                    full_name=spec["full_name"],
                    hashed_password=hash_password(spec["password"]),
                    role=spec["role"],
                    is_active=True,
                )
                db.add(user)
        db.commit()
    except Exception as exc:
        db.rollback()
        logger.warning("Could not seed default auth users: %s", exc)
    finally:
        db.close()


def authenticate_user(db: Session, identifier: str, password: str) -> Tuple[str, User]:
    """
    Verify user credentials and issue a signed JWT access token.
    Raises AuthenticationError (HTTP 401) if invalid.
    """
    clean_id = identifier.strip().lower()
    if not clean_id or not password:
        raise AuthenticationError("Email/username and password are required.")

    user: Optional[User] = (
        db.query(User)
        .filter(or_(User.email == clean_id, User.username == clean_id))
        .first()
    )

    if user is None or not verify_password(password, user.hashed_password):
        logger.warning("Failed login attempt for identifier='%s'", clean_id)
        raise AuthenticationError("Invalid email/username or password.")

    if not user.is_active:
        raise AuthenticationError("Account is disabled.")

    settings = get_settings()
    token = create_access_token(
        subject=str(user.id),
        role=user.role,
        username=user.username,
        email=user.email,
    )
    logger.info("User authenticated: username=%s role=%s", user.username, user.role)
    return token, user


def register_user(
    db: Session,
    email: str,
    username: str,
    full_name: str,
    password: str,
    role: str = "GRID_OPERATOR",
) -> Tuple[str, User]:
    """
    Register a new user account.
    Self-registration for ADMIN is forbidden (HTTP 403).
    """
    if role == "ADMIN":
        raise AuthorizationError("ADMIN role cannot be self-assigned during registration.")

    clean_email = email.strip().lower()
    clean_username = username.strip().lower()

    existing = (
        db.query(User)
        .filter(or_(User.email == clean_email, User.username == clean_username))
        .first()
    )
    if existing is not None:
        raise ValidationError("A user with that email or username already exists.")

    user = User(
        email=clean_email,
        username=clean_username,
        full_name=full_name.strip(),
        hashed_password=hash_password(password),
        role=role,
        is_active=True,
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    token = create_access_token(
        subject=str(user.id),
        role=user.role,
        username=user.username,
        email=user.email,
    )
    logger.info("User registered: username=%s role=%s", user.username, user.role)
    return token, user
