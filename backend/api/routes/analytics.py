"""
backend/api/routes/analytics.py
───────────────────────────────
Analytics, evaluation, anomaly, component, and admin retraining endpoints:
- GET  /api/v1/actuals
- GET  /api/v1/metrics
- GET  /api/v1/anomalies
- GET  /api/v1/model/components
- POST /api/v1/model/retrain  (ADMIN only)
"""

from datetime import date
import logging
from typing import Any, Dict, Literal, Optional

from fastapi import APIRouter, Depends, Query, status
from pydantic import BaseModel, Field

from api.core.security import require_roles
from api.services.analytics import (
    get_actuals,
    get_anomalies,
    get_metrics,
    get_model_components,
    trigger_model_retrain,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Analytics & Model Operations"])


class RetrainRequest(BaseModel):
    """Request body for POST /api/v1/model/retrain."""

    granularity: Literal["daily", "weekly", "all"] = Field(
        default="daily",
        description="Target model granularity to retrain.",
    )


@router.get(
    "/actuals",
    status_code=status.HTTP_200_OK,
    summary="Get historical actual electricity demand",
)
async def read_actuals(
    granularity: Literal["daily", "weekly"] = Query("daily"),
    start_date: Optional[date] = Query(None),
    end_date: Optional[date] = Query(None),
) -> Dict[str, Any]:
    """Retrieve historical German national grid load actuals (MW) with train/test split tags."""
    return get_actuals(granularity=granularity, start_date=start_date, end_date=end_date)


@router.get(
    "/metrics",
    status_code=status.HTTP_200_OK,
    summary="Get model evaluation and baseline comparison metrics",
)
async def read_metrics(
    granularity: Literal["daily", "weekly"] = Query("daily"),
) -> Dict[str, Any]:
    """Retrieve Prophet vs. Naive & Seasonal-Naive metrics, ranges, and calibration data."""
    return get_metrics(granularity=granularity)


@router.get(
    "/anomalies",
    status_code=status.HTTP_200_OK,
    summary="Get prediction-interval anomaly signals",
)
async def read_anomalies(
    granularity: Literal["daily", "weekly"] = Query("daily"),
    sensitivity: float = Query(1.0, gt=0.0, le=5.0),
) -> Dict[str, Any]:
    """Compute and return spike/drop anomaly investigation signals at the given sensitivity."""
    return get_anomalies(granularity=granularity, sensitivity=sensitivity)


@router.get(
    "/model/components",
    status_code=status.HTTP_200_OK,
    summary="Get Prophet model decomposition components",
)
async def read_model_components(
    granularity: Literal["daily", "weekly"] = Query("daily"),
) -> Dict[str, Any]:
    """Retrieve trend, weekly seasonality, yearly seasonality, holidays, and changepoints."""
    return get_model_components(granularity=granularity)


@router.post(
    "/model/retrain",
    status_code=status.HTTP_200_OK,
    summary="Trigger model retraining (ADMIN only)",
)
async def retrain_model(
    payload: Optional[RetrainRequest] = None,
    current_user: Dict[str, Any] = Depends(require_roles("ADMIN")),
) -> Dict[str, Any]:
    """
    Trigger training-only Prophet model refit.
    Strictly restricted to ADMIN role. Non-admin users receive HTTP 403.
    """
    granularity = payload.granularity if payload else "daily"
    return trigger_model_retrain(
        granularity=granularity,
        triggered_by=current_user.get("username", "admin"),
    )
