"""
tests/api/test_auth_and_analytics.py
────────────────────────────────────
Integration tests for authentication, RBAC authorization, and analytics endpoints:
- POST /api/v1/auth/login
- POST /api/v1/auth/register
- GET  /api/v1/auth/me
- GET  /api/v1/actuals
- GET  /api/v1/metrics
- GET  /api/v1/anomalies
- GET  /api/v1/model/components
- POST /api/v1/model/retrain (ADMIN-only enforcement)
"""

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from api.core.config import Settings
from api.models.base import reset_db_engine
from backend.main import create_app


@pytest.fixture(scope="module")
def api_client(tmp_path_factory):
    """TestClient backed by a fresh SQLite DB and real ML artifacts."""
    tmp_dir = tmp_path_factory.mktemp("auth_db")
    db_path = tmp_dir / "test_auth.db"
    real_settings = Settings()
    test_settings = Settings(
        DATABASE_URL=f"sqlite:///{db_path.as_posix()}",
        DATA_DIR=real_settings.DATA_DIR,
        ARTIFACTS_DIR=real_settings.ARTIFACTS_DIR,
        MANIFEST_PATH=real_settings.MANIFEST_PATH,
    )

    reset_db_engine()
    with (
        patch("api.models.base.get_settings", return_value=test_settings),
        patch("api.services.auth.get_settings", return_value=test_settings),
        patch("api.core.security.get_settings", return_value=test_settings),
    ):
        app = create_app()
        with TestClient(app, raise_server_exceptions=False) as client:
            yield client
        reset_db_engine()


def _login(client: TestClient, identifier: str, password: str):
    return client.post(
        "/api/v1/auth/login",
        json={"identifier": identifier, "password": password},
    )


class TestAuthEndpoints:
    def test_login_operator_succeeds(self, api_client: TestClient):
        res = _login(api_client, "operator@energywise.io", "Operator123!")
        assert res.status_code == 200
        data = res.json()
        assert "access_token" in data
        assert data["user"]["role"] == "GRID_OPERATOR"

    def test_login_planner_succeeds(self, api_client: TestClient):
        res = _login(api_client, "planner@energywise.io", "Planner123!")
        assert res.status_code == 200
        assert res.json()["user"]["role"] == "ENERGY_PLANNER"

    def test_login_admin_succeeds(self, api_client: TestClient):
        res = _login(api_client, "admin@energywise.io", "Admin123!")
        assert res.status_code == 200
        assert res.json()["user"]["role"] == "ADMIN"

    def test_login_invalid_password_returns_401(self, api_client: TestClient):
        res = _login(api_client, "operator@energywise.io", "WrongPass!")
        assert res.status_code == 401

    def test_auth_me_requires_token(self, api_client: TestClient):
        res = api_client.get("/api/v1/auth/me")
        assert res.status_code == 401

    def test_auth_me_returns_profile_with_valid_token(self, api_client: TestClient):
        login_res = _login(api_client, "operator", "Operator123!")
        token = login_res.json()["access_token"]
        res = api_client.get(
            "/api/v1/auth/me",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert res.status_code == 200
        assert res.json()["username"] == "operator"

    def test_register_cannot_self_assign_admin(self, api_client: TestClient):
        res = api_client.post(
            "/api/v1/auth/register",
            json={
                "email": "attacker@energywise.io",
                "username": "attacker",
                "full_name": "Attacker",
                "password": "Password123!",
                "role": "ADMIN",
            },
        )
        assert res.status_code == 403

    def test_register_new_operator_succeeds(self, api_client: TestClient):
        res = api_client.post(
            "/api/v1/auth/register",
            json={
                "email": "newop@energywise.io",
                "username": "newop",
                "full_name": "New Operator",
                "password": "Password123!",
                "role": "GRID_OPERATOR",
            },
        )
        assert res.status_code == 201
        assert res.json()["user"]["role"] == "GRID_OPERATOR"


class TestAnalyticsEndpoints:
    def test_actuals_daily_returns_real_opsd_data(self, api_client: TestClient):
        res = api_client.get(
            "/api/v1/actuals",
            params={"granularity": "daily", "start_date": "2019-01-05", "end_date": "2019-01-15"},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["count"] == 11
        splits = {row["date"]: row["split"] for row in data["actuals"]}
        assert splits["2019-01-09"] == "train"
        assert splits["2019-01-10"] == "test"

    def test_metrics_daily_and_weekly(self, api_client: TestClient):
        for g in ("daily", "weekly"):
            res = api_client.get("/api/v1/metrics", params={"granularity": g})
            assert res.status_code == 200
            data = res.json()
            assert data["granularity"] == g
            assert "MAE_MW" in data["prophet"]
            assert "RMSE_MW" in data["prophet"]
            assert "Seasonal_Naive" in data["baselines"]
            assert "Naive" in data["baselines"]

    def test_anomalies_sensitivity_changes_alert_count(self, api_client: TestClient):
        res_strict = api_client.get(
            "/api/v1/anomalies", params={"granularity": "daily", "sensitivity": 0.5}
        )
        res_wide = api_client.get(
            "/api/v1/anomalies", params={"granularity": "daily", "sensitivity": 2.0}
        )
        assert res_strict.status_code == 200
        assert res_wide.status_code == 200
        alerts_strict = (
            res_strict.json()["summary"]["n_drop_anomaly"]
            + res_strict.json()["summary"]["n_spike_anomaly"]
        )
        alerts_wide = (
            res_wide.json()["summary"]["n_drop_anomaly"]
            + res_wide.json()["summary"]["n_spike_anomaly"]
        )
        assert alerts_strict > alerts_wide

    def test_model_components_returns_all_sections(self, api_client: TestClient):
        res = api_client.get("/api/v1/model/components", params={"granularity": "daily"})
        assert res.status_code == 200
        data = res.json()
        assert len(data["trend"]) > 0
        assert len(data["weekly"]) == 7
        assert len(data["yearly"]) > 0
        assert len(data["holidays"]) > 0
        assert len(data["changepoints"]) > 0


class TestAdminRetrainAuthorization:
    def test_retrain_unauthenticated_returns_401(self, api_client: TestClient):
        res = api_client.post("/api/v1/model/retrain", json={"granularity": "daily"})
        assert res.status_code == 401

    def test_retrain_operator_returns_403(self, api_client: TestClient):
        token = _login(api_client, "operator@energywise.io", "Operator123!").json()["access_token"]
        res = api_client.post(
            "/api/v1/model/retrain",
            json={"granularity": "daily"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert res.status_code == 403

    def test_retrain_planner_returns_403(self, api_client: TestClient):
        token = _login(api_client, "planner@energywise.io", "Planner123!").json()["access_token"]
        res = api_client.post(
            "/api/v1/model/retrain",
            json={"granularity": "daily"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert res.status_code == 403

    def test_retrain_admin_succeeds_200(self, api_client: TestClient):
        token = _login(api_client, "admin@energywise.io", "Admin123!").json()["access_token"]
        res = api_client.post(
            "/api/v1/model/retrain",
            json={"granularity": "daily"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["success"] is True
        assert data["status"] == "completed"
        assert "run_id" in data
        assert "updated_model_version" in data
