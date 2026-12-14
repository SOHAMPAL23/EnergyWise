import React, { useCallback, useEffect, useState } from "react";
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
import { Info, SlidersHorizontal } from "lucide-react";
import AnomalyBadge from "../components/AnomalyBadge";
import AnomalySummary from "../components/AnomalySummary";
import EmptyState from "../components/EmptyState";
import ErrorState from "../components/ErrorState";
import LoadingState from "../components/LoadingState";
import { useForecastSettings } from "../hooks/useForecastSettings";
import energyApi from "../services/energyApi";
import { extractApiErrorMessage, formatMW } from "../utils/formatters";

export default function AnomaliesPage() {
  const { granularity, setGranularity, sensitivity, setSensitivity } = useForecastSettings();
  const [data, setData] = useState(null);
  const [filterType, setFilterType] = useState("ALL");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const fetchAnomalies = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const res = await energyApi.getAnomalies({ granularity, sensitivity });
      setData(res);
    } catch (err) {
      setError(extractApiErrorMessage(err, "Unable to load anomaly signals."));
    } finally {
      setLoading(false);
    }
  }, [granularity, sensitivity]);

  useEffect(() => {
    fetchAnomalies();
  }, [fetchAnomalies]);

  const rows = (data?.anomalies || []).filter((r) => {
    if (filterType === "ALL") return true;
    return r.classification === filterType;
  });

  const chartData = (data?.anomalies || []).map((r) => ({
    date: r.date,
    actual: r.actual_demand,
    band: [r.lower_bound, r.upper_bound],
    forecast: r.forecast,
  }));

  return (
    <div className="space-y-6">
      {/* Header & Controls */}
      <div className="flex flex-col justify-between gap-4 lg:flex-row lg:items-end">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Anomaly Investigation Signals
          </h1>
          <p className="mt-1 text-sm text-slate-500">
            Observations falling outside scaled Prophet prediction intervals
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-4 rounded-xl border border-slate-200 bg-white p-3 shadow-sm">
          <div role="group" aria-label="Anomaly granularity" className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-0.5">
            {["daily", "weekly"].map((g) => (
              <button
                key={g}
                type="button"
                onClick={() => setGranularity(g)}
                aria-pressed={granularity === g}
                className={`rounded-md px-3 py-1.5 text-xs font-semibold capitalize ${
                  granularity === g ? "bg-brand-600 text-white" : "text-slate-600"
                }`}
              >
                {g}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-2">
            <SlidersHorizontal className="h-4 w-4 text-brand-600" aria-hidden="true" />
            <label htmlFor="sensitivity-select" className="text-xs font-semibold text-slate-700">
              Sensitivity:
            </label>
            <select
              id="sensitivity-select"
              value={sensitivity}
              onChange={(e) => setSensitivity(Number(e.target.value))}
              className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-800 focus:border-brand-600 focus:outline-none"
            >
              <option value={0.5}>0.5x (Strict)</option>
              <option value={1.0}>1.0x (Default 95%)</option>
              <option value={1.5}>1.5x (Moderate)</option>
              <option value={2.0}>2.0x (Wide)</option>
              <option value={2.5}>2.5x (Very Wide)</option>
            </select>
          </div>
        </div>
      </div>

      {/* Explicit Investigation Signal Disclaimer */}
      <div
        role="note"
        className="flex items-start gap-3 rounded-xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-900"
      >
        <Info className="mt-0.5 h-5 w-5 shrink-0 text-amber-700" aria-hidden="true" />
        <div>
          <p className="font-semibold">
            Anomalies are investigation signals and are not proof of abnormal behavior.
          </p>
          <p className="mt-0.5 text-xs text-amber-800">
            Flags indicate actual load outside the scaled prediction interval (e.g., due to COVID-19 demand shifts or interval miscalibration). Always review with a domain expert.
          </p>
        </div>
      </div>

      {loading ? (
        <LoadingState message={`Evaluating anomalies at ${sensitivity}x sensitivity...`} />
      ) : error ? (
        <ErrorState title="Anomaly evaluation failed" message={error} onRetry={fetchAnomalies} />
      ) : (
        <>
          <AnomalySummary summary={data?.summary} sensitivity={sensitivity} />

          {/* Chart */}
          {chartData.length > 0 && (
            <section
              aria-label="Anomaly detection bounds chart"
              className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm"
            >
              <h2 className="mb-3 text-base font-semibold text-slate-900">
                Actual Load vs Scaled Expected Bounds ({sensitivity}x)
              </h2>
              <div className="h-72 w-full" role="img" aria-label="Anomaly bounds chart">
                <ResponsiveContainer width="100%" height="100%">
                  <ComposedChart data={chartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="date" tick={{ fontSize: 11 }} minTickGap={24} />
                    <YAxis tick={{ fontSize: 11 }} tickFormatter={(v) => `${Math.round(v / 1000)}k`} domain={["auto", "auto"]} />
                    <Tooltip
                      formatter={(val, name) =>
                        Array.isArray(val)
                          ? [`${formatMW(val[0])} – ${formatMW(val[1])}`, "Expected Band"]
                          : [formatMW(val), name]
                      }
                    />
                    <Legend />
                    <Area type="monotone" dataKey="band" name="Expected Interval" fill="#bae6fd" stroke="none" fillOpacity={0.45} />
                    <Line type="monotone" dataKey="actual" name="Actual Demand (MW)" stroke="#0f172a" strokeWidth={2} dot={false} />
                    <Line type="monotone" dataKey="forecast" name="Forecast (MW)" stroke="#0284c7" strokeWidth={1.5} strokeDasharray="4 4" dot={false} />
                  </ComposedChart>
                </ResponsiveContainer>
              </div>
            </section>
          )}

          {/* Filter + Table */}
          <section aria-label="Anomaly signals table" className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 px-5 py-3">
              <h2 className="text-sm font-semibold text-slate-900">
                Detected Observations ({rows.length})
              </h2>
              <div className="flex items-center gap-2">
                <label htmlFor="classification-filter" className="text-xs font-medium text-slate-600">
                  Filter:
                </label>
                <select
                  id="classification-filter"
                  value={filterType}
                  onChange={(e) => setFilterType(e.target.value)}
                  className="rounded-lg border border-slate-300 px-2.5 py-1 text-xs font-medium text-slate-800"
                >
                  <option value="ALL">All Classifications</option>
                  <option value="SPIKE_ANOMALY">SPIKE Only</option>
                  <option value="DROP_ANOMALY">DROP Only</option>
                  <option value="NORMAL">NORMAL Only</option>
                </select>
              </div>
            </div>

            {rows.length === 0 ? (
              <EmptyState title="No matching records" description="No observations match the selected filter." />
            ) : (
              <div className="max-h-96 overflow-x-auto">
                <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                  <thead className="bg-slate-50 text-slate-600">
                    <tr>
                      <th scope="col" className="px-4 py-2.5 font-semibold">Timestamp</th>
                      <th scope="col" className="px-4 py-2.5 font-semibold">Actual Demand</th>
                      <th scope="col" className="px-4 py-2.5 font-semibold">Expected Lower</th>
                      <th scope="col" className="px-4 py-2.5 font-semibold">Expected Upper</th>
                      <th scope="col" className="px-4 py-2.5 font-semibold">Deviation Magnitude</th>
                      <th scope="col" className="px-4 py-2.5 font-semibold">Classification</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {rows.slice(0, 100).map((r) => (
                      <tr key={r.timestamp} className="hover:bg-slate-50">
                        <td className="px-4 py-2 font-medium text-slate-900">{r.date}</td>
                        <td className="px-4 py-2 font-semibold text-slate-800">{formatMW(r.actual_demand)}</td>
                        <td className="px-4 py-2 text-slate-600">{formatMW(r.lower_bound)}</td>
                        <td className="px-4 py-2 text-slate-600">{formatMW(r.upper_bound)}</td>
                        <td className="px-4 py-2 font-medium text-slate-700">{formatMW(r.deviation_magnitude)}</td>
                        <td className="px-4 py-2">
                          <AnomalyBadge classification={r.classification} />
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        </>
      )}
    </div>
  );
}
