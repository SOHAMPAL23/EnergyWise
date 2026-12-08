"""
backend/api/schemas/auth.py
───────────────────────────
Pydantic schemas for authentication and user identity.
"""

from typing import Literal, Optional

from pydantic import BaseModel, Field


class LoginRequest(BaseModel):
    """Credentials for POST /api/v1/auth/login."""

    identifier: Optional[str] = Field(
        None,
        description="Email address or username.",
        examples=["operator@energywise.io"],
    )
    email: Optional[str] = Field(
        None,
        description="Alias for identifier (email).",
    )
    username: Optional[str] = Field(
        None,
        description="Alias for identifier (username).",
    )
    password: str = Field(
        ...,
        min_length=1,
        description="User password.",
    )

    def resolved_identifier(self) -> str:
        val = (self.identifier or self.email or self.username or "").strip()
        return val


class RegisterRequest(BaseModel):
    """Payload for POST /api/v1/auth/register."""

    email: str = Field(..., min_length=3, max_length=255)
    username: str = Field(..., min_length=2, max_length=100)
    full_name: str = Field(..., min_length=1, max_length=255)
    password: str = Field(..., min_length=8, max_length=128)
    role: Literal["GRID_OPERATOR", "ENERGY_PLANNER", "ADMIN"] = Field(
        default="GRID_OPERATOR",
        description="Requested role (ADMIN cannot be self-assigned).",
    )


class UserProfile(BaseModel):
    """Public user profile returned to authenticated clients."""

    id: int
    email: str
    username: str
    full_name: str
    role: Literal["GRID_OPERATOR", "ENERGY_PLANNER", "ADMIN"]
    is_active: bool


class TokenResponse(BaseModel):
    """Response returned upon successful login or registration."""

    access_token: str
    token_type: str = "bearer"
    expires_in: int
    user: UserProfile
