import React, { useCallback, useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Award, BarChart3, BookOpen, Calendar } from "lucide-react";
import EmptyState from "../components/EmptyState";
import ErrorState from "../components/ErrorState";
import LoadingState from "../components/LoadingState";
import MetricCard from "../components/MetricCard";
import { useForecastSettings } from "../hooks/useForecastSettings";
import energyApi from "../services/energyApi";
import { extractApiErrorMessage, formatDateTime, formatMW, formatNumber } from "../utils/formatters";

export default function PerformancePage() {
  const { granularity, setGranularity } = useForecastSettings();
  const [metrics, setMetrics] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const loadMetrics = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const res = await energyApi.getMetrics({ granularity });
      setMetrics(res);
    } catch (err) {
      setError(extractApiErrorMessage(err, "Unable to load model performance metrics."));
    } finally {
      setLoading(false);
    }
  }, [granularity]);

  useEffect(() => {
    loadMetrics();
  }, [loadMetrics]);

  if (loading) {
    return <LoadingState message="Loading model evaluation metrics..." />;
  }

  if (error) {
    return <ErrorState title="Performance metrics unavailable" message={error} onRetry={loadMetrics} />;
  }

  if (!metrics) {
    return <EmptyState title="No metrics available" description="Evaluation metrics could not be found." />;
  }

  const prophet = metrics.prophet || {};
  const snaive = metrics.baselines?.Seasonal_Naive || {};
  const naive = metrics.baselines?.Naive || {};

  const comparisonData = [
    {
      model: "Prophet",
      MAE: Number(prophet.MAE_MW ?? 0),
      RMSE: Number(prophet.RMSE_MW ?? 0),
    },
    {
      model: "Seasonal Naive",
      MAE: Number(snaive.MAE_MW ?? 0),
      RMSE: Number(snaive.RMSE_MW ?? 0),
    },
    {
      model: "Naive",
      MAE: Number(naive.MAE_MW ?? 0),
      RMSE: Number(naive.RMSE_MW ?? 0),
    },
  ];

  return (
    <div className="space-y-6">
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Model Performance &amp; Benchmarks
          </h1>
          <p className="mt-1 text-sm text-slate-500">
            Hold-out test evaluation comparing Prophet against Naive and Seasonal-Naive baselines
          </p>
        </div>

        <div
          role="group"
          aria-label="Performance granularity"
          className="inline-flex rounded-lg border border-slate-200 bg-white p-1 shadow-sm"
        >
          {["daily", "weekly"].map((g) => (
            <button
              key={g}
              type="button"
              onClick={() => setGranularity(g)}
              aria-pressed={granularity === g}
              className={`rounded-md px-3.5 py-1.5 text-sm font-medium capitalize ${
                granularity === g ? "bg-brand-600 text-white" : "text-slate-600"
              }`}
            >
              {g}
            </button>
          ))}
        </div>
      </div>

      {/* Key Metrics */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <MetricCard
          label="Prophet MAE"
          value={formatMW(prophet.MAE_MW)}
          subtitle={`MAPE: ${formatNumber(prophet.MAPE_pct, 2)}%`}
          badge={metrics.model_version}
          icon={Award}
        />
        <MetricCard
          label="Prophet RMSE"
          value={formatMW(prophet.RMSE_MW)}
          subtitle={`R²: ${formatNumber(prophet.R2_score, 3)}`}
          icon={BarChart3}
        />
        <MetricCard
          label="Training Range"
          value={metrics.training_range || "—"}
          subtitle={`Trained: ${formatDateTime(metrics.trained_at)}`}
          icon={Calendar}
        />
        <MetricCard
          label="Test Range"
          value={metrics.test_range || "—"}
          subtitle={`95% Coverage: ${formatNumber(prophet.coverage_95_pct, 1)}%`}
          icon={BookOpen}
        />
      </div>

      {/* Methodology Card */}
      <section aria-label="Evaluation Methodology" className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <h2 className="text-base font-semibold text-slate-900">Evaluation Methodology</h2>
        <p className="mt-2 text-sm leading-relaxed text-slate-600">
          {metrics.evaluation_methodology}
        </p>
        <div className="mt-3 flex flex-wrap gap-3 text-xs text-slate-600">
          <span className="rounded-lg bg-slate-100 px-3 py-1 font-medium">
            Model ID: <strong>{metrics.model_id}</strong>
          </span>
          <span className="rounded-lg bg-slate-100 px-3 py-1 font-medium">
            Model Version: <strong>{metrics.model_version}</strong>
          </span>
          <span className="rounded-lg bg-slate-100 px-3 py-1 font-medium">
            Training Timestamp: <strong>{formatDateTime(metrics.trained_at)}</strong>
          </span>
        </div>
      </section>

      {/* Model Comparison Chart & Table */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <section aria-label="Model Comparison Chart" className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <h2 className="mb-3 text-base font-semibold text-slate-900">
            Baseline vs Prophet Error Comparison (MW)
          </h2>
          <div className="h-72 w-full" role="img" aria-label="Model error comparison bar chart">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={comparisonData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="model" tick={{ fontSize: 12 }} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip formatter={(v) => formatMW(v)} />
                <Legend />
                <Bar dataKey="MAE" name="MAE (MW)" fill="#0284c7" radius={[4, 4, 0, 0]} />
                <Bar dataKey="RMSE" name="RMSE (MW)" fill="#0f172a" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section aria-label="Model Comparison Table" className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <h2 className="mb-3 text-base font-semibold text-slate-900">
            Detailed Benchmark Breakdown
          </h2>
          <div className="overflow-x-auto">
            <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
              <thead className="bg-slate-50 text-slate-600">
                <tr>
                  <th scope="col" className="px-3 py-2.5 font-semibold">Model</th>
                  <th scope="col" className="px-3 py-2.5 font-semibold">MAE (MW)</th>
                  <th scope="col" className="px-3 py-2.5 font-semibold">RMSE (MW)</th>
                  <th scope="col" className="px-3 py-2.5 font-semibold">MAPE (%)</th>
                  <th scope="col" className="px-3 py-2.5 font-semibold">R²</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                <tr className="bg-brand-50/40 font-semibold">
                  <td className="px-3 py-2.5 text-brand-900">Prophet ({metrics.model_version})</td>
                  <td className="px-3 py-2.5">{formatMW(prophet.MAE_MW)}</td>
                  <td className="px-3 py-2.5">{formatMW(prophet.RMSE_MW)}</td>
                  <td className="px-3 py-2.5">{formatNumber(prophet.MAPE_pct, 2)}%</td>
                  <td className="px-3 py-2.5">{formatNumber(prophet.R2_score, 3)}</td>
                </tr>
                <tr>
                  <td className="px-3 py-2.5 font-medium text-slate-800">Seasonal-Naive</td>
                  <td className="px-3 py-2.5">{formatMW(snaive.MAE_MW)}</td>
                  <td className="px-3 py-2.5">{formatMW(snaive.RMSE_MW)}</td>
                  <td className="px-3 py-2.5">{formatNumber(snaive.MAPE_pct, 2)}%</td>
                  <td className="px-3 py-2.5">{formatNumber(snaive.R2_score, 3)}</td>
                </tr>
                <tr>
                  <td className="px-3 py-2.5 font-medium text-slate-800">Naive</td>
                  <td className="px-3 py-2.5">{formatMW(naive.MAE_MW)}</td>
                  <td className="px-3 py-2.5">{formatMW(naive.RMSE_MW)}</td>
                  <td className="px-3 py-2.5">{formatNumber(naive.MAPE_pct, 2)}%</td>
                  <td className="px-3 py-2.5">{formatNumber(naive.R2_score, 3)}</td>
                </tr>
              </tbody>
            </table>
          </div>
          <p className="mt-4 text-xs text-slate-500">
            {metrics.prophet_beats_seasonal_naive
              ? `Prophet outperforms Seasonal-Naive on MAE by ${Math.abs(
                  metrics.prophet_vs_seasonal_naive_MAE_change_pct || 0
                ).toFixed(1)}%.`
              : "Note: On weekly aggregation, 52-week Seasonal-Naive achieves lower MAE due to the 2020 COVID-19 demand shift."}
          </p>
        </section>
      </div>
    </div>
  );
}
