import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Activity, AlertTriangle, BarChart2, Calendar, Cpu } from "lucide-react";
import AnomalySummary from "../components/AnomalySummary";
import EmptyState from "../components/EmptyState";
import ErrorState from "../components/ErrorState";
import ForecastSummary from "../components/ForecastSummary";
import LoadingState from "../components/LoadingState";
import MetricCard from "../components/MetricCard";
import ModelStatus from "../components/ModelStatus";
import { useForecastSettings } from "../hooks/useForecastSettings";
import energyApi from "../services/energyApi";
import { extractApiErrorMessage, formatDateShort, formatMW, formatNumber } from "../utils/formatters";

export default function DashboardPage() {
  const { granularity, setGranularity, sensitivity } = useForecastSettings();
  const [forecast, setForecast] = useState([]);
  const [actuals, setActuals] = useState([]);
  const [metrics, setMetrics] = useState(null);
  const [anomalies, setAnomalies] = useState(null);
  const [health, setHealth] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  // Use the evaluation test window so Actual vs Forecast & Uncertainty Intervals align directly
  const startDate = granularity === "daily" ? "2020-07-01" : "2020-01-06";
  const endDate = granularity === "daily" ? "2020-09-30" : "2020-09-21";

  const loadDashboard = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const [forecastData, actualsData, metricsData, anomalyData, healthData] =
        await Promise.all([
          energyApi.getForecast({
            granularity,
            start_date: startDate,
            end_date: endDate,
          }),
          energyApi.getActuals({
            granularity,
            start_date: startDate,
            end_date: endDate,
          }),
          energyApi.getMetrics({ granularity }),
          energyApi.getAnomalies({ granularity, sensitivity }),
          energyApi.getHealth().catch(() => null),
        ]);

      setForecast(Array.isArray(forecastData) ? forecastData : []);
      setActuals(actualsData?.actuals || []);
      setMetrics(metricsData);
      setAnomalies(anomalyData);
      setHealth(healthData);
    } catch (err) {
      setError(extractApiErrorMessage(err, "Unable to load dashboard data."));
    } finally {
      setLoading(false);
    }
  }, [granularity, sensitivity, startDate, endDate]);

  useEffect(() => {
    loadDashboard();
  }, [loadDashboard]);

  const chartData = useMemo(() => {
    const actualMap = new Map(
      actuals.map((a) => [formatDateShort(a.date || a.timestamp), a.actual_demand])
    );
    return forecast.map((f) => {
      const d = formatDateShort(f.timestamp);
      return {
        date: d,
        forecast: Number(f.forecast.toFixed(1)),
        lower_bound: Number(f.lower_bound.toFixed(1)),
        upper_bound: Number(f.upper_bound.toFixed(1)),
        interval_band: [Number(f.lower_bound.toFixed(1)), Number(f.upper_bound.toFixed(1))],
        actual: actualMap.get(d) ?? null,
      };
    });
  }, [forecast, actuals]);

  if (loading) {
    return <LoadingState message="Loading EnergyWise dashboard..." />;
  }

  if (error) {
    return <ErrorState title="Dashboard unavailable" message={error} onRetry={loadDashboard} />;
  }

  const prophetMetrics = metrics?.prophet || {};
  const anomalyCount =
    (anomalies?.summary?.n_drop_anomaly ?? 0) + (anomalies?.summary?.n_spike_anomaly ?? 0);

  return (
    <div className="space-y-6">
      {/* Header & Granularity Toggle */}
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Energy Demand Dashboard
          </h1>
          <p className="mt-1 text-sm text-slate-500">
            Real-time overview of Prophet forecasts, evaluation metrics, and anomaly signals
          </p>
        </div>

        <div
          role="group"
          aria-label="Forecast granularity"
          className="inline-flex rounded-lg border border-slate-200 bg-white p-1 shadow-sm"
        >
          {["daily", "weekly"].map((g) => (
            <button
              key={g}
              type="button"
              onClick={() => setGranularity(g)}
              aria-pressed={granularity === g}
              className={`rounded-md px-3.5 py-1.5 text-sm font-medium capitalize transition ${
                granularity === g
                  ? "bg-brand-600 text-white"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              {g}
            </button>
          ))}
        </div>
      </div>

      {/* Top KPI Metric Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <MetricCard
          label="Model MAE"
          value={formatMW(prophetMetrics.MAE_MW)}
          subtitle={`Granularity: ${granularity}`}
          badge={metrics?.model_version || "v2"}
          icon={BarChart2}
        />
        <MetricCard
          label="Model RMSE"
          value={formatMW(prophetMetrics.RMSE_MW)}
          subtitle={`R² Score: ${formatNumber(prophetMetrics.R2_score, 3)}`}
          icon={Activity}
        />
        <MetricCard
          label="Recent Anomalies"
          value={String(anomalyCount)}
          subtitle={`Alert rate: ${anomalies?.summary?.alert_rate_pct ?? 0}%`}
          badge={`${sensitivity}x`}
          icon={AlertTriangle}
        />
        <MetricCard
          label="Last Trained"
          value={formatDateShort(metrics?.trained_at)}
          subtitle={`Train rows: ${metrics?.split?.n_train ?? "—"}`}
          badge={metrics?.region || "DE"}
          icon={Calendar}
        />
      </div>

      {/* Main Actual vs Forecast + Uncertainty Chart */}
      <section
        aria-label="Actual vs Forecast Chart"
        className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm"
      >
        <div className="mb-4 flex flex-col justify-between gap-2 sm:flex-row sm:items-center">
          <div>
            <h2 className="text-lg font-semibold text-slate-900">
              Actual vs Forecast Demand ({granularity})
            </h2>
            <p className="text-xs text-slate-500">
              Showing {startDate} to {endDate} with 95% prediction uncertainty interval
            </p>
          </div>
          <div className="flex items-center gap-2 text-xs text-slate-500">
            <Cpu className="h-4 w-4 text-brand-600" aria-hidden="true" />
            <span>Model: {metrics?.model_id || `prophet-${granularity}-v2`}</span>
          </div>
        </div>

        {chartData.length === 0 ? (
          <EmptyState
            title="No forecast points"
            description="No forecast records were returned for this window."
          />
        ) : (
          <div className="h-80 w-full" role="img" aria-label="Actual versus forecast demand chart">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={chartData} margin={{ top: 10, right: 20, left: 10, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="date" tick={{ fontSize: 11 }} minTickGap={24} />
                <YAxis
                  tick={{ fontSize: 11 }}
                  tickFormatter={(v) => `${Math.round(v / 1000)}k`}
                  domain={["auto", "auto"]}
                />
                <Tooltip
                  formatter={(value, name) => {
                    if (Array.isArray(value)) {
                      return [`${formatMW(value[0])} – ${formatMW(value[1])}`, "95% Interval"];
                    }
                    return [formatMW(value), name];
                  }}
                />
                <Legend />
                <Area
                  type="monotone"
                  dataKey="interval_band"
                  name="Uncertainty Interval (95%)"
                  fill="#bae6fd"
                  stroke="none"
                  fillOpacity={0.45}
                />
                <Line
                  type="monotone"
                  dataKey="actual"
                  name="Actual Demand (MW)"
                  stroke="#0f172a"
                  strokeWidth={2}
                  dot={false}
                />
                <Line
                  type="monotone"
                  dataKey="forecast"
                  name="Prophet Forecast (MW)"
                  stroke="#0284c7"
                  strokeWidth={2}
                  strokeDasharray="5 3"
                  dot={false}
                />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        )}
      </section>

      {/* Reusable Summary Cards */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <ModelStatus granularity={granularity} metrics={metrics} health={health} />
        <ForecastSummary points={forecast} granularity={granularity} />
        <AnomalySummary summary={anomalies?.summary} sensitivity={sensitivity} />
      </div>
    </div>
  );
}
