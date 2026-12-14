import React, { useCallback, useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Calendar, GitCommitHorizontal, Layers } from "lucide-react";
import EmptyState from "../components/EmptyState";
import ErrorState from "../components/ErrorState";
import LoadingState from "../components/LoadingState";
import { useForecastSettings } from "../hooks/useForecastSettings";
import energyApi from "../services/energyApi";
import { extractApiErrorMessage, formatMW } from "../utils/formatters";

export default function ComponentsPage() {
  const { granularity, setGranularity } = useForecastSettings();
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const loadComponents = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const res = await energyApi.getModelComponents({ granularity });
      setData(res);
    } catch (err) {
      setError(extractApiErrorMessage(err, "Unable to load model decomposition components."));
    } finally {
      setLoading(false);
    }
  }, [granularity]);

  useEffect(() => {
    loadComponents();
  }, [loadComponents]);

  if (loading) {
    return <LoadingState message="Loading Prophet decomposition components..." />;
  }

  if (error) {
    return <ErrorState title="Components unavailable" message={error} onRetry={loadComponents} />;
  }

  if (!data) {
    return <EmptyState title="No component data" description="No decomposition components found." />;
  }

  const trend = data.trend || [];
  const weekly = data.weekly || [];
  const yearly = data.yearly || [];
  const holidays = data.holidays || [];
  const changepoints = data.changepoints || [];

  return (
    <div className="space-y-6">
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Model Decomposition Components
          </h1>
          <p className="mt-1 text-sm text-slate-500">
            Prophet additive components: trend, weekly/yearly seasonalities, German holiday effects, and changepoints
          </p>
        </div>

        <div
          role="group"
          aria-label="Component granularity"
          className="inline-flex rounded-lg border border-slate-200 bg-white p-1 shadow-sm"
        >
          {["daily", "weekly"].map((g) => (
            <button
              key={g}
              type="button"
              onClick={() => setGranularity(g)}
              aria-pressed={granularity === g}
              className={`rounded-md px-3.5 py-1.5 text-sm font-medium capitalize transition ${
                granularity === g ? "bg-brand-600 text-white" : "text-slate-600 hover:text-slate-900"
              }`}
            >
              {g}
            </button>
          ))}
        </div>
      </div>

      {/* 1. Trend */}
      <section aria-label="Trend Component" className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="mb-3 flex items-center gap-2">
          <Layers className="h-5 w-5 text-brand-600" aria-hidden="true" />
          <h2 className="text-lg font-semibold text-slate-900">Trend Component (MW)</h2>
        </div>
        <div className="h-64 w-full" role="img" aria-label="Prophet trend component chart">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={trend}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="ds" tick={{ fontSize: 11 }} minTickGap={30} />
              <YAxis tick={{ fontSize: 11 }} domain={["auto", "auto"]} />
              <Tooltip formatter={(v) => formatMW(v)} />
              <Legend />
              <Line type="monotone" dataKey="trend" name="Trend (MW)" stroke="#0284c7" strokeWidth={2} dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </section>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* 2. Weekly Seasonality */}
        <section aria-label="Weekly Seasonality" className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <h2 className="mb-3 text-lg font-semibold text-slate-900">Weekly Seasonality</h2>
          {weekly.length === 0 ? (
            <EmptyState
              title="Not applicable for weekly model"
              description="Weekly seasonality is captured by the daily model; weekly-aggregated data has one point per Monday."
            />
          ) : (
            <div className="h-64 w-full" role="img" aria-label="Weekly seasonality bar chart">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={weekly}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="day" tick={{ fontSize: 11 }} />
                  <YAxis tick={{ fontSize: 11 }} />
                  <Tooltip formatter={(v) => formatMW(v)} />
                  <ReferenceLine y={0} stroke="#94a3b8" />
                  <Bar dataKey="effect_mw" name="Weekly Effect (MW)" fill="#0284c7" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </section>

        {/* 3. Yearly Seasonality */}
        <section aria-label="Yearly Seasonality" className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <h2 className="mb-3 text-lg font-semibold text-slate-900">Yearly Seasonality</h2>
          <div className="h-64 w-full" role="img" aria-label="Yearly seasonality line chart">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={yearly}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="ds" tick={{ fontSize: 11 }} minTickGap={30} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip formatter={(v) => formatMW(v)} />
                <ReferenceLine y={0} stroke="#94a3b8" />
                <Line type="monotone" dataKey="effect_mw" name="Yearly Effect (MW)" stroke="#0d9488" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      {/* 4. Holiday Effects & 5. Changepoints */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <section aria-label="Holiday Effects" className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="mb-3 flex items-center gap-2">
            <Calendar className="h-5 w-5 text-amber-600" aria-hidden="true" />
            <h2 className="text-lg font-semibold text-slate-900">German Holiday Effects</h2>
          </div>
          {holidays.length === 0 ? (
            <EmptyState title="No holiday spikes" description="No active holiday effects in this horizon." />
          ) : (
            <div className="max-h-72 overflow-y-auto">
              <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                <thead className="bg-slate-50 text-slate-600">
                  <tr>
                    <th scope="col" className="px-3 py-2 font-semibold">Date</th>
                    <th scope="col" className="px-3 py-2 font-semibold">Holiday</th>
                    <th scope="col" className="px-3 py-2 font-semibold">Effect (MW)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {holidays.map((h, idx) => (
                    <tr key={`${h.ds}-${h.holiday}-${idx}`}>
                      <td className="px-3 py-2 font-medium text-slate-800">{h.ds}</td>
                      <td className="px-3 py-2 text-slate-700">{h.holiday}</td>
                      <td
                        className={`px-3 py-2 font-semibold ${
                          h.effect_mw < 0 ? "text-amber-700" : "text-emerald-700"
                        }`}
                      >
                        {formatMW(h.effect_mw)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>

        <section aria-label="Detected Changepoints" className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="mb-3 flex items-center gap-2">
            <GitCommitHorizontal className="h-5 w-5 text-purple-600" aria-hidden="true" />
            <h2 className="text-lg font-semibold text-slate-900">
              Trend Changepoints ({changepoints.length})
            </h2>
          </div>
          <p className="mb-3 text-xs text-slate-500">
            Dates automatically placed in the first {granularity === "daily" ? "90%" : "80%"} of the training window where Prophet allowed trend slope adjustments.
          </p>
          <div className="flex flex-wrap gap-2">
            {changepoints.map((cp) => (
              <span
                key={cp.ds}
                className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-700"
              >
                {cp.ds}
              </span>
            ))}
          </div>
        </section>
      </div>
    </div>
  );
}
