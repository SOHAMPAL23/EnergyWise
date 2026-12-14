import React from "react";
import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, waitFor, fireEvent } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { AuthProvider } from "../context/AuthContext";
import { AppRoutes } from "../App";
import energyApi from "../services/energyApi";
import { extractApiErrorMessage } from "../utils/formatters";

vi.mock("../services/energyApi", () => ({
  default: {
    login: vi.fn(),
    register: vi.fn(),
    getMe: vi.fn(),
    getHealth: vi.fn(),
    getForecast: vi.fn(),
    getActuals: vi.fn(),
    getMetrics: vi.fn(),
    getAnomalies: vi.fn(),
    getModelComponents: vi.fn(),
    retrainModel: vi.fn(),
  },
}));

const MOCK_USER_OPERATOR = {
  id: 1,
  email: "operator@energywise.io",
  username: "operator",
  full_name: "Grid Operator",
  role: "GRID_OPERATOR",
  is_active: true,
};

const MOCK_USER_ADMIN = {
  id: 3,
  email: "admin@energywise.io",
  username: "admin",
  full_name: "System Administrator",
  role: "ADMIN",
  is_active: true,
};

const MOCK_METRICS = {
  granularity: "daily",
  model_id: "prophet-daily-v2",
  model_version: "v2",
  trained_at: "2026-10-07T05:17:15+00:00",
  dataset_version: "2020-10-06",
  region: "DE",
  training_range: "2015-01-01..2019-01-09",
  test_range: "2019-01-10..2020-09-30",
  evaluation_methodology: "Fixed-origin multi-step evaluation with 7-fold training-only CV.",
  split: { n_train: 1470, n_test: 630 },
  prophet: { MAE_MW: 3239.57, RMSE_MW: 4051.09, MAPE_pct: 6.25, R2_score: 0.641, coverage_95_pct: 60.79 },
  baselines: {
    Seasonal_Naive: { MAE_MW: 6152.28, RMSE_MW: 7508.85, MAPE_pct: 11.91, R2_score: -0.233 },
    Naive: { MAE_MW: 12228.52, RMSE_MW: 13965.83, MAPE_pct: 24.36, R2_score: -3.267 },
  },
  prophet_beats_seasonal_naive: true,
  prophet_vs_seasonal_naive_MAE_change_pct: -47.34,
};

const MOCK_FORECAST = [
  {
    timestamp: "2019-01-09T00:00:00",
    forecast: 64000,
    lower_bound: 60500,
    upper_bound: 67500,
    granularity: "daily",
    model_version: "v2",
  },
  {
    timestamp: "2019-01-10T00:00:00",
    forecast: 63638,
    lower_bound: 60368,
    upper_bound: 66973,
    granularity: "daily",
    model_version: "v2",
  },
];

const MOCK_ACTUALS = {
  granularity: "daily",
  train_end: "2019-01-09",
  test_start: "2019-01-10",
  actuals: [
    { date: "2019-01-09", timestamp: "2019-01-09T00:00:00", actual_demand: 65100, split: "train" },
    { date: "2019-01-10", timestamp: "2019-01-10T00:00:00", actual_demand: 64724, split: "test" },
  ],
};

const MOCK_ANOMALIES = {
  granularity: "daily",
  sensitivity: 1.0,
  disclaimer: "Anomalies are investigation signals and are not proof of abnormal behavior.",
  summary: { n_total: 3, n_normal: 1, n_drop_anomaly: 1, n_spike_anomaly: 1, alert_rate_pct: 66.7 },
  anomalies: [
    {
      timestamp: "2019-02-25T00:00:00",
      date: "2019-02-25",
      actual_demand: 55000,
      forecast: 63000,
      lower_bound: 60000,
      upper_bound: 66000,
      deviation_magnitude: 8000,
      classification: "DROP_ANOMALY",
    },
    {
      timestamp: "2019-02-26T00:00:00",
      date: "2019-02-26",
      actual_demand: 70000,
      forecast: 63000,
      lower_bound: 60000,
      upper_bound: 66000,
      deviation_magnitude: 7000,
      classification: "SPIKE_ANOMALY",
    },
    {
      timestamp: "2019-02-27T00:00:00",
      date: "2019-02-27",
      actual_demand: 63500,
      forecast: 63000,
      lower_bound: 60000,
      upper_bound: 66000,
      deviation_magnitude: 500,
      classification: "NORMAL",
    },
  ],
};

const MOCK_COMPONENTS = {
  granularity: "daily",
  model_id: "prophet-daily-v2",
  model_version: "v2",
  trend: [{ ds: "2019-01-10", trend: 57605 }],
  weekly: [{ day_index: 0, day: "Monday", effect_mw: 2427 }],
  yearly: [{ ds: "2019-01-10", month_day: "01-10", effect_mw: 2024 }],
  holidays: [{ ds: "2019-01-01", holiday: "New Year's Day", effect_mw: -4500 }],
  changepoints: [{ ds: "2016-05-01" }],
};

function renderWithAuth(initialRoute = "/", user = null) {
  sessionStorage.clear();
  localStorage.clear();
  if (user) {
    sessionStorage.setItem("energywise_access_token", "mock-jwt-token");
    sessionStorage.setItem("energywise_user", JSON.stringify(user));
  }
  return render(
    <AuthProvider>
      <MemoryRouter initialEntries={[initialRoute]}>
        <AppRoutes />
      </MemoryRouter>
    </AuthProvider>
  );
}

describe("EnergyWise Frontend Test Suite", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    energyApi.getHealth.mockResolvedValue({ status: "healthy", models: { daily: { available: true } } });
    energyApi.getForecast.mockResolvedValue(MOCK_FORECAST);
    energyApi.getActuals.mockResolvedValue(MOCK_ACTUALS);
    energyApi.getMetrics.mockResolvedValue(MOCK_METRICS);
    energyApi.getAnomalies.mockResolvedValue(MOCK_ANOMALIES);
    energyApi.getModelComponents.mockResolvedValue(MOCK_COMPONENTS);
  });

  it("1. renders Login page with email/username, password, and submit button", () => {
    renderWithAuth("/login");
    expect(screen.getByLabelText(/email or username/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/password/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /sign in/i })).toBeInTheDocument();
  });

  it("2. displays error message on Login failure (401)", async () => {
    energyApi.login.mockRejectedValueOnce({
      response: { status: 401, data: { detail: "Invalid email/username or password." } },
    });
    renderWithAuth("/login");
    fireEvent.change(screen.getByLabelText(/email or username/i), { target: { value: "operator" } });
    fireEvent.change(screen.getByLabelText(/password/i), { target: { value: "wrong" } });
    fireEvent.click(screen.getByRole("button", { name: /sign in/i }));

    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(/invalid email\/username or password/i);
    });
  });

  it("3. authenticates successfully and navigates to Dashboard", async () => {
    energyApi.login.mockResolvedValueOnce({
      access_token: "jwt-123",
      user: MOCK_USER_OPERATOR,
    });
    renderWithAuth("/login");
    fireEvent.change(screen.getByLabelText(/email or username/i), { target: { value: "operator" } });
    fireEvent.change(screen.getByLabelText(/password/i), { target: { value: "Operator123!" } });
    fireEvent.click(screen.getByRole("button", { name: /sign in/i }));

    await waitFor(() => {
      expect(screen.getByText(/energy demand dashboard/i)).toBeInTheDocument();
    });
  });

  it("4. renders Dashboard with KPI metrics, ModelStatus, ForecastSummary, AnomalySummary", async () => {
    renderWithAuth("/", MOCK_USER_OPERATOR);
    await waitFor(() => {
      expect(screen.getByText(/energy demand dashboard/i)).toBeInTheDocument();
      expect(screen.getByText(/3,239.6 MW/i)).toBeInTheDocument();
      expect(screen.getByText(/4,051.1 MW/i)).toBeInTheDocument();
      expect(screen.getByText(/model status/i)).toBeInTheDocument();
      expect(screen.getByText(/forecast summary/i)).toBeInTheDocument();
      expect(screen.getAllByText(/anomaly signals/i).length).toBeGreaterThan(0);
    });
  });

  it("5. renders Forecast chart and distinguishes train/test periods", async () => {
    renderWithAuth("/forecast", MOCK_USER_OPERATOR);
    await waitFor(() => {
      expect(screen.getByText(/interactive demand forecast/i)).toBeInTheDocument();
      expect(screen.getByRole("img", { name: /demand forecast chart/i })).toBeInTheDocument();
      expect(screen.getAllByText(/train period/i).length).toBeGreaterThan(0);
      expect(screen.getAllByText(/test period/i).length).toBeGreaterThan(0);
    });
  });

  it("6. calls GET /api/v1/forecast when toggling daily/weekly", async () => {
    renderWithAuth("/forecast", MOCK_USER_OPERATOR);
    await waitFor(() => expect(energyApi.getForecast).toHaveBeenCalledTimes(1));

    const weeklyBtn = screen.getByRole("button", { name: /weekly/i });
    fireEvent.click(weeklyBtn);

    await waitFor(() => {
      expect(energyApi.getForecast).toHaveBeenCalledWith(
        expect.objectContaining({ granularity: "weekly" })
      );
    });
  });

  it("7. calls GET /api/v1/forecast when date range changes", async () => {
    renderWithAuth("/forecast", MOCK_USER_OPERATOR);
    await waitFor(() => expect(energyApi.getForecast).toHaveBeenCalledTimes(1));

    const startInput = screen.getByLabelText(/start date/i);
    fireEvent.change(startInput, { target: { value: "2019-01-01" } });

    await waitFor(() => {
      expect(energyApi.getForecast).toHaveBeenCalledWith(
        expect.objectContaining({ start_date: "2019-01-01" })
      );
    });
  });

  it("8. handles API failure (503 / 500) with error state and retry button", async () => {
    energyApi.getForecast.mockRejectedValueOnce({
      response: { status: 503, data: { detail: "Model artifact missing." } },
    });
    renderWithAuth("/forecast", MOCK_USER_OPERATOR);

    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(/model artifact missing/i);
      expect(screen.getByRole("button", { name: /retry/i })).toBeInTheDocument();
    });
  });

  it("9. renders empty state when forecast returns empty array", async () => {
    energyApi.getForecast.mockResolvedValueOnce([]);
    renderWithAuth("/forecast", MOCK_USER_OPERATOR);

    await waitFor(() => {
      expect(screen.getByText(/no forecast data returned/i)).toBeInTheDocument();
    });
  });

  it("10. renders Components page with trend, weekly, yearly, holidays, changepoints", async () => {
    renderWithAuth("/components", MOCK_USER_OPERATOR);
    await waitFor(() => {
      expect(screen.getByText(/model decomposition components/i)).toBeInTheDocument();
      expect(screen.getByText(/trend component/i)).toBeInTheDocument();
      expect(screen.getByText(/weekly seasonality/i)).toBeInTheDocument();
      expect(screen.getByText(/yearly seasonality/i)).toBeInTheDocument();
      expect(screen.getAllByText(/german holiday effects/i).length).toBeGreaterThan(0);
      expect(screen.getByText(/trend changepoints/i)).toBeInTheDocument();
    });
  });

  it("11. renders Anomalies page with non-color-only badges and disclaimer", async () => {
    renderWithAuth("/anomalies", MOCK_USER_OPERATOR);
    await waitFor(() => {
      expect(screen.getAllByText(/anomalies are investigation signals and are not proof of abnormal behavior/i).length).toBeGreaterThan(0);
      expect(screen.getAllByText("SPIKE").length).toBeGreaterThan(0);
      expect(screen.getAllByText("DROP").length).toBeGreaterThan(0);
      expect(screen.getAllByText("NORMAL").length).toBeGreaterThan(0);
    });
  });

  it("12. calls /api/v1/anomalies when sensitivity changes", async () => {
    renderWithAuth("/anomalies", MOCK_USER_OPERATOR);
    await waitFor(() => expect(energyApi.getAnomalies).toHaveBeenCalledTimes(1));

    const select = screen.getByLabelText(/sensitivity/i);
    fireEvent.change(select, { target: { value: "2" } });

    await waitFor(() => {
      expect(energyApi.getAnomalies).toHaveBeenCalledWith(
        expect.objectContaining({ sensitivity: 2 })
      );
    });
  });

  it("13. renders Performance page with Prophet vs Baseline comparison", async () => {
    renderWithAuth("/performance", MOCK_USER_OPERATOR);
    await waitFor(() => {
      expect(screen.getByText(/model performance & benchmarks/i)).toBeInTheDocument();
      expect(screen.getAllByText(/seasonal-naive/i).length).toBeGreaterThan(0);
      expect(screen.getByText(/evaluation methodology/i)).toBeInTheDocument();
    });
  });

  it("14. shows Retrain Model button for ADMIN and displays run ID after retraining", async () => {
    energyApi.retrainModel.mockResolvedValueOnce({
      run_id: "retrain-daily-abcd1234",
      status: "completed",
      success: true,
      updated_model_version: "v2.1",
      timestamp: "2026-12-05T10:00:00+00:00",
    });

    renderWithAuth("/settings", MOCK_USER_ADMIN);
    const retrainBtn = await screen.findByRole("button", { name: /retrain model/i });
    fireEvent.click(retrainBtn);

    await waitFor(() => {
      expect(energyApi.retrainModel).toHaveBeenCalled();
      expect(screen.getByText(/retrain-daily-abcd1234/i)).toBeInTheDocument();
      expect(screen.getAllByText(/v2\.1/i).length).toBeGreaterThan(0);
    });
  });

  it("15. hides Retrain Model control for non-ADMIN users", async () => {
    renderWithAuth("/settings", MOCK_USER_OPERATOR);
    await waitFor(() => {
      expect(screen.getByText(/model & system settings/i)).toBeInTheDocument();
    });
    expect(screen.queryByRole("button", { name: /retrain model/i })).not.toBeInTheDocument();
  });

  it("16. toggles mobile navigation drawer", async () => {
    renderWithAuth("/", MOCK_USER_OPERATOR);
    await waitFor(() => expect(screen.getByText(/energy demand dashboard/i)).toBeInTheDocument());

    const menuBtn = screen.getByRole("button", { name: /open navigation menu/i });
    fireEvent.click(menuBtn);
    expect(screen.getByRole("navigation", { name: /mobile navigation/i })).toBeInTheDocument();
  });

  it("17. correctly normalizes HTTP 401, 403, 422, 500, and 503 error messages", () => {
    expect(extractApiErrorMessage({ response: { status: 401 } })).toMatch(/session has expired/i);
    expect(extractApiErrorMessage({ response: { status: 403 } })).toMatch(/permission/i);
    expect(extractApiErrorMessage({ response: { status: 422, data: { detail: "Invalid range" } } })).toBe("Invalid range");
    expect(extractApiErrorMessage({ response: { status: 503 } })).toMatch(/unavailable/i);
    expect(extractApiErrorMessage({ response: { status: 500 } })).toMatch(/server error/i);
  });
});
