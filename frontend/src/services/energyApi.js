import apiClient from "./apiClient";

export const energyApi = {
  // Authentication
  async login({ identifier, password }) {
    const { data } = await apiClient.post("/auth/login", {
      identifier,
      password,
    });
    return data;
  },

  async register({ email, username, full_name, password, role }) {
    const { data } = await apiClient.post("/auth/register", {
      email,
      username,
      full_name,
      password,
      role,
    });
    return data;
  },

  async getMe() {
    const { data } = await apiClient.get("/auth/me");
    return data;
  },

  // Health
  async getHealth() {
    const { data } = await apiClient.get("/health");
    return data;
  },

  // Forecasting
  async getForecast({ granularity, start_date, end_date }) {
    const { data } = await apiClient.get("/forecast", {
      params: { granularity, start_date, end_date },
    });
    return data;
  },

  // Historical actuals
  async getActuals({ granularity, start_date, end_date }) {
    const { data } = await apiClient.get("/actuals", {
      params: { granularity, start_date, end_date },
    });
    return data;
  },

  // Evaluation & baseline metrics
  async getMetrics({ granularity }) {
    const { data } = await apiClient.get("/metrics", {
      params: { granularity },
    });
    return data;
  },

  // Anomaly signals
  async getAnomalies({ granularity, sensitivity = 1.0 }) {
    const { data } = await apiClient.get("/anomalies", {
      params: { granularity, sensitivity },
    });
    return data;
  },

  // Prophet decomposition components
  async getModelComponents({ granularity }) {
    const { data } = await apiClient.get("/model/components", {
      params: { granularity },
    });
    return data;
  },

  // Admin-only model retraining
  async retrainModel({ granularity = "daily" }) {
    const { data } = await apiClient.post("/model/retrain", { granularity });
    return data;
  },
};

export default energyApi;
