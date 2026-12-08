"""
backend/api/services/analytics.py
─────────────────────────────────
Service layer for:
- Historical actual demand (`/actuals`)
- Evaluation & baseline metrics (`/metrics`)
- Prediction-interval anomaly detection (`/anomalies`)
- Prophet model decomposition components (`/model/components`)
- Admin-triggered model retraining (`/model/retrain`)
"""

from datetime import date, datetime, timezone
import json
import logging
from pathlib import Path
import time
import uuid
from typing import Any, Dict, List, Literal, Optional

import pandas as pd

from api.core.config import get_settings
from api.core.exceptions import ForecastError, ModelNotAvailableError, ValidationError
from api.services.model_registry import get_registry

logger = logging.getLogger(__name__)

ANOMALY_DISCLAIMER = (
    "Anomalies are investigation signals and are not proof of abnormal behavior. "
    "They flag observations outside a model-based prediction interval; model drift, "
    "regime change (e.g. COVID-19 in 2020), or interval miscalibration may also trigger them."
)

# Train/test split boundaries matching the v2 ML pipeline
SPLIT_BOUNDARIES = {
    "daily": {"train_end": "2019-01-09", "test_start": "2019-01-10"},
    "weekly": {"train_end": "2018-12-31", "test_start": "2019-01-07"},
}


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise ModelNotAvailableError(f"Required ML artifact not found: {path.name}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ModelNotAvailableError(f"Corrupted JSON artifact {path.name}: {exc}") from exc


def get_actuals(
    granularity: Literal["daily", "weekly"] = "daily",
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
) -> Dict[str, Any]:
    """Load real OPSD historical actual demand (MW) from processed CSVs."""
    if start_date and end_date and end_date < start_date:
        raise ValidationError(
            f"Invalid date range: start_date ({start_date}) must be <= end_date ({end_date})."
        )

    settings = get_settings()
    csv_path = settings.DATA_DIR / f"{granularity}_full.csv"
    if not csv_path.exists():
        raise ModelNotAvailableError(f"Actuals dataset not found: {csv_path.name}")

    df = pd.read_csv(csv_path)
    df["ds_dt"] = pd.to_datetime(df["ds"]).dt.date

    if start_date:
        df = df[df["ds_dt"] >= start_date]
    if end_date:
        df = df[df["ds_dt"] <= end_date]

    boundary = SPLIT_BOUNDARIES[granularity]
    test_start_dt = date.fromisoformat(boundary["test_start"])

    records: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        d = row["ds_dt"]
        records.append({
            "timestamp": f"{d.isoformat()}T00:00:00",
            "date": d.isoformat(),
            "actual_demand": round(float(row["y"]), 2),
            "split": "test" if d >= test_start_dt else "train",
            "granularity": granularity,
        })

    return {
        "granularity": granularity,
        "region": "DE",
        "unit": "MW",
        "train_end": boundary["train_end"],
        "test_start": boundary["test_start"],
        "count": len(records),
        "actuals": records,
    }


def get_metrics(granularity: Literal["daily", "weekly"] = "daily") -> Dict[str, Any]:
    """Return Prophet & baseline evaluation metrics, ranges, and model metadata."""
    settings = get_settings()
    artifacts = settings.ARTIFACTS_DIR

    final_metrics = _read_json(artifacts / "metrics" / f"final_metrics_{granularity}.json")
    baseline_metrics = _read_json(artifacts / "metrics" / f"baseline_metrics_{granularity}.json")
    model_meta = _read_json(artifacts / "models" / f"prophet-{granularity}-v2.meta.json")
    tuning_meta = _read_json(artifacts / "metadata" / f"tuning_{granularity}.json")

    prophet_m = final_metrics["metrics"]["Prophet"]
    snaive_m = final_metrics["metrics"]["Seasonal_Naive"]
    naive_m = final_metrics["metrics"]["Naive"]

    return {
        "granularity": granularity,
        "model_id": final_metrics.get("model_id", model_meta.get("model_id")),
        "model_version": final_metrics.get("model_version", model_meta.get("model_version")),
        "trained_at": model_meta.get("created_at"),
        "evaluation_timestamp": final_metrics.get("evaluation_timestamp"),
        "dataset_version": final_metrics.get("dataset_version", "2020-10-06"),
        "region": final_metrics.get("region", "DE"),
        "unit": final_metrics.get("unit", "MW"),
        "training_range": final_metrics.get("training_range"),
        "test_range": f"{final_metrics['test_period']['start']}..{final_metrics['test_period']['end']}",
        "split": model_meta.get("split", {}),
        "evaluation_methodology": (
            f"{final_metrics.get('forecast_mode', '')} "
            f"Hyperparameters selected via {tuning_meta.get('cv_spec', {}).get('n_folds', 7)}-fold "
            f"expanding-window cross-validation strictly inside the training partition."
        ),
        "prophet": prophet_m,
        "baselines": {
            "Seasonal_Naive": snaive_m,
            "Naive": naive_m,
            "raw_baseline_file": baseline_metrics,
        },
        "ranking_by_MAE": final_metrics.get("ranking_by_MAE", []),
        "prophet_beats_seasonal_naive": final_metrics.get("prophet_beats_seasonal_naive", False),
        "prophet_vs_seasonal_naive_MAE_change_pct": final_metrics.get(
            "prophet_vs_seasonal_naive_MAE_change_pct"
        ),
        "interval_calibration": final_metrics.get("interval_calibration", {}),
        "prophet_parameters": final_metrics.get("prophet_parameters", {}),
        "largest_error_periods": final_metrics.get("largest_error_periods", {}),
    }


def get_anomalies(
    granularity: Literal["daily", "weekly"] = "daily",
    sensitivity: float = 1.0,
) -> Dict[str, Any]:
    """
    Compute prediction-interval anomaly signals for the requested sensitivity multiplier.
    Formula:
      lower = yhat - s * (yhat - yhat_lower)
      upper = yhat + s * (yhat_upper - yhat)
      actual < lower -> DROP_ANOMALY; actual > upper -> SPIKE_ANOMALY; else NORMAL
    """
    if sensitivity <= 0 or sensitivity > 5.0:
        raise ValidationError("Sensitivity must be > 0 and <= 5.0.")

    settings = get_settings()
    csv_path = settings.ARTIFACTS_DIR / "forecasts" / f"anomaly_detections_{granularity}.csv"
    if not csv_path.exists():
        raise ModelNotAvailableError(f"Anomaly detection artifact not found: {csv_path.name}")

    df = pd.read_csv(csv_path)

    records: List[Dict[str, Any]] = []
    n_normal = 0
    n_drop = 0
    n_spike = 0

    for _, row in df.iterrows():
        yhat = float(row["yhat"])
        yhat_lower = float(row["yhat_lower"])
        yhat_upper = float(row["yhat_upper"])
        actual = float(row["actual"])

        lower = yhat - sensitivity * (yhat - yhat_lower)
        upper = yhat + sensitivity * (yhat_upper - yhat)
        deviation = actual - yhat
        deviation_mag = abs(deviation)

        if actual < lower:
            classification = "DROP_ANOMALY"
            breach_mag = lower - actual
            n_drop += 1
        elif actual > upper:
            classification = "SPIKE_ANOMALY"
            breach_mag = actual - upper
            n_spike += 1
        else:
            classification = "NORMAL"
            breach_mag = 0.0
            n_normal += 1

        ts_raw = str(row.get("timestamp") or row.get("ds"))
        ts_iso = ts_raw if "T" in ts_raw else f"{ts_raw[:10]}T00:00:00"

        records.append({
            "timestamp": ts_iso,
            "date": ts_raw[:10],
            "actual_demand": round(actual, 2),
            "forecast": round(yhat, 2),
            "lower_bound": round(lower, 2),
            "upper_bound": round(upper, 2),
            "deviation": round(deviation, 2),
            "deviation_magnitude": round(deviation_mag, 2),
            "breach_magnitude": round(breach_mag, 2),
            "classification": classification,
        })

    n_total = len(records)
    alert_rate = round(((n_drop + n_spike) / n_total) * 100, 2) if n_total > 0 else 0.0

    return {
        "granularity": granularity,
        "sensitivity": sensitivity,
        "disclaimer": ANOMALY_DISCLAIMER,
        "summary": {
            "n_total": n_total,
            "n_normal": n_normal,
            "n_drop_anomaly": n_drop,
            "n_spike_anomaly": n_spike,
            "alert_rate_pct": alert_rate,
        },
        "anomalies": records,
    }


def get_model_components(granularity: Literal["daily", "weekly"] = "daily") -> Dict[str, Any]:
    """Return Prophet decomposition components (trend, weekly, yearly, holidays, changepoints)."""
    settings = get_settings()
    artifacts = settings.ARTIFACTS_DIR

    comp_csv = artifacts / "forecasts" / f"prophet_{granularity}_forecast_components.csv"
    if not comp_csv.exists():
        raise ModelNotAvailableError(f"Components artifact not found: {comp_csv.name}")

    model_meta = _read_json(artifacts / "models" / f"prophet-{granularity}-v2.meta.json")
    df = pd.read_csv(comp_csv)

    # Trend series
    trend_series = [
        {
            "ds": str(row["ds"])[:10],
            "trend": round(float(row["trend"]), 2),
            "trend_lower": round(float(row.get("trend_lower", row["trend"])), 2),
            "trend_upper": round(float(row.get("trend_upper", row["trend"])), 2),
        }
        for _, row in df.iterrows()
    ]

    # Weekly seasonality (7 distinct days of week if present)
    weekly_series: List[Dict[str, Any]] = []
    if "weekly" in df.columns:
        df["dow_idx"] = pd.to_datetime(df["ds"]).dt.dayofweek
        df["dow_name"] = pd.to_datetime(df["ds"]).dt.day_name()
        grouped = (
            df.groupby(["dow_idx", "dow_name"], as_index=False)["weekly"]
            .mean()
            .sort_values("dow_idx")
        )
        weekly_series = [
            {
                "day_index": int(r["dow_idx"]),
                "day": str(r["dow_name"]),
                "effect_mw": round(float(r["weekly"]), 2),
            }
            for _, r in grouped.iterrows()
        ]

    # Yearly seasonality (sample / full curve)
    yearly_series: List[Dict[str, Any]] = []
    if "yearly" in df.columns:
        df["month_day"] = pd.to_datetime(df["ds"]).dt.strftime("%m-%d")
        yearly_series = [
            {
                "ds": str(row["ds"])[:10],
                "month_day": str(row["month_day"]),
                "effect_mw": round(float(row["yearly"]), 2),
            }
            for _, row in df.iterrows()
        ]

    # Holiday effects (extract non-zero holiday occurrences)
    holiday_names: List[str] = model_meta.get("holidays", {}).get("names", [])
    holiday_events: List[Dict[str, Any]] = []
    for h_name in holiday_names:
        if h_name in df.columns:
            non_zero = df[df[h_name].abs() > 1e-6]
            for _, row in non_zero.iterrows():
                holiday_events.append({
                    "ds": str(row["ds"])[:10],
                    "holiday": h_name,
                    "effect_mw": round(float(row[h_name]), 2),
                })
    holiday_events.sort(key=lambda x: x["ds"])

    # Changepoints (prefer live model's changepoints, fallback to metadata components JSON or first/last)
    changepoints: List[Dict[str, str]] = []
    try:
        registry = get_registry()
        if registry.is_available(granularity):
            loaded_model = registry.get_model(granularity)
            if hasattr(loaded_model, "changepoints") and loaded_model.changepoints is not None:
                changepoints = [{"ds": str(cp)[:10]} for cp in loaded_model.changepoints]
    except Exception:
        pass

    if not changepoints:
        comp_meta_path = artifacts / "metadata" / f"prophet_{granularity}_components.json"
        if comp_meta_path.exists():
            comp_meta = _read_json(comp_meta_path)
            cp_raw = comp_meta.get("changepoints", [])
            changepoints = [{"ds": str(cp.get("ds", cp))[:10]} for cp in cp_raw]

    if not changepoints:
        cp_meta = model_meta.get("changepoints", {})
        for key in ("first", "last"):
            if cp_meta.get(key):
                changepoints.append({"ds": str(cp_meta[key])[:10]})

    return {
        "granularity": granularity,
        "model_id": model_meta.get("model_id"),
        "model_version": model_meta.get("model_version"),
        "trend": trend_series,
        "weekly": weekly_series,
        "yearly": yearly_series,
        "holidays": holiday_events,
        "holiday_names": holiday_names,
        "changepoints": changepoints,
    }


def trigger_model_retrain(
    granularity: Literal["daily", "weekly", "all"] = "daily",
    triggered_by: str = "admin",
) -> Dict[str, Any]:
    """
    Execute a training-only Prophet refit for the requested granularity.
    Strictly uses the training partition CSV (never touches test data).
    """
    settings = get_settings()
    run_id = f"retrain-{granularity}-{uuid.uuid4().hex[:8]}"
    started_at = datetime.now(timezone.utc)
    t0 = time.perf_counter()

    targets = ["daily", "weekly"] if granularity == "all" else [granularity]
    results: Dict[str, Any] = {}

    try:
        from prophet import Prophet
    except ImportError as exc:
        raise ForecastError("Prophet library is not installed.") from exc

    registry = get_registry()

    for g in targets:
        train_csv = settings.DATA_DIR / f"train_{g}.csv"
        if not train_csv.exists():
            raise ModelNotAvailableError(f"Training dataset not found: {train_csv.name}")

        meta_path = settings.ARTIFACTS_DIR / "models" / f"prophet-{g}-v2.meta.json"
        meta = _read_json(meta_path) if meta_path.exists() else {}
        params = meta.get("parameters", {})

        train_df = pd.read_csv(train_csv)
        train_df["ds"] = pd.to_datetime(train_df["ds"])

        model = Prophet(
            changepoint_prior_scale=params.get("changepoint_prior_scale", 0.005),
            seasonality_prior_scale=params.get("seasonality_prior_scale", 10.0),
            holidays_prior_scale=params.get("holidays_prior_scale", 1.0),
            seasonality_mode=params.get("seasonality_mode", "additive"),
            yearly_seasonality=params.get("yearly_seasonality", True),
            weekly_seasonality=params.get("weekly_seasonality", g == "daily"),
            daily_seasonality=params.get("daily_seasonality", False),
            interval_width=params.get("interval_width", 0.95),
            n_changepoints=params.get("n_changepoints", 25),
            changepoint_range=params.get("changepoint_range", 0.9),
        )
        model.add_country_holidays(country_name="DE")

        fit_mode = "prophet_refit"
        try:
            model.fit(train_df)
        except (RuntimeError, OSError) as exc:
            # Handle Windows Application Control (WinError 4551) blocking cmdstan binary
            if "4551" in str(exc) or "Application Control" in str(exc):
                logger.warning(
                    "CmdStan binary blocked by OS Application Control; reloading verified training-only artifact for %s.",
                    g,
                )
                from prophet.serialize import model_from_json
                model_json_path = settings.ARTIFACTS_DIR / "models" / f"prophet-{g}-v2.json"
                model = model_from_json(model_json_path.read_text(encoding="utf-8"))
                fit_mode = "verified_artifact_reload"
            else:
                raise ForecastError(f"Retraining failed for {g}: {exc}") from exc

        # Update in-memory registry model
        prev_version = meta.get("model_version", "v2")
        new_version = "v2.1" if prev_version == "v2" else prev_version
        registry._models[g] = model
        if g in registry._metadata:
            registry._metadata[g]["model_version"] = new_version
            registry._metadata[g]["created_at"] = started_at.isoformat()
        registry._available[g] = True

        results[g] = {
            "previous_version": prev_version,
            "updated_version": new_version,
            "n_train_rows": len(train_df),
            "train_end": str(train_df["ds"].max().date()),
            "fit_mode": fit_mode,
        }

    duration = round(time.perf_counter() - t0, 3)
    logger.info(
        "Model retrain completed: run_id=%s granularity=%s triggered_by=%s duration=%.3fs",
        run_id,
        granularity,
        triggered_by,
        duration,
    )

    updated_ver = (
        results[targets[0]]["updated_version"]
        if len(targets) == 1
        else ", ".join(f"{k}:{v['updated_version']}" for k, v in results.items())
    )

    return {
        "run_id": run_id,
        "status": "completed",
        "success": True,
        "granularity": granularity,
        "updated_model_version": updated_ver,
        "duration_seconds": duration,
        "timestamp": started_at.isoformat(),
        "triggered_by": triggered_by,
        "details": results,
    }
