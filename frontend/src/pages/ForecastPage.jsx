import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { CalendarRange, Info } from "lucide-react";
import EmptyState from "../components/EmptyState";
import ErrorState from "../components/ErrorState";
import LoadingState from "../components/LoadingState";
import { useForecastSettings } from "../hooks/useForecastSettings";
import energyApi from "../services/energyApi";
import { extractApiErrorMessage, formatDateShort, formatMW } from "../utils/formatters";

export default function ForecastPage() {
  const { granularity, setGranularity } = useForecastSettings();
  // Default range spans the train/test boundary (2019-01-10) so both periods are visible
  const [startDate, setStartDate] = useState("2018-12-01");
  const [endDate, setEndDate] = useState("2019-03-31");

  const [forecast, setForecast] = useState([]);
  const [actuals, setActuals] = useState([]);
  const [splitInfo, setSplitInfo] = useState({ train_end: "2019-01-09", test_start: "2019-01-10" });
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const fetchForecast = useCallback(async () => {
    if (!startDate || !endDate) return;
    setLoading(true);
    setError("");
    try {
      const [forecastRes, actualsRes] = await Promise.all([
        energyApi.getForecast({
          granularity,
          start_date: startDate,
          end_date: endDate,
        }),
        energyApi.getActuals({
          granularity,
          start_date: startDate,
          end_date: endDate,
        }).catch(() => null),
      ]);

      setForecast(Array.isArray(forecastRes) ? forecastRes : []);
      if (actualsRes) {
        setActuals(actualsRes.actuals || []);
        setSplitInfo({
          train_end: actualsRes.train_end || "2019-01-09",
          test_start: actualsRes.test_start || "2019-01-10",
        });
      } else {
        setActuals([]);
      }
    } catch (err) {
      setError(extractApiErrorMessage(err, "Failed to load forecast data."));
    } finally {
      setLoading(false);
    }
  }, [granularity, startDate, endDate]);

  useEffect(() => {
    fetchForecast();
  }, [fetchForecast]);

  const chartData = useMemo(() => {
    const actualMap = new Map(
      actuals.map((a) => [formatDateShort(a.date || a.timestamp), a])
    );

    return forecast.map((f) => {
      const dateKey = formatDateShort(f.timestamp);
      const act = actualMap.get(dateKey);
      const period = dateKey >= splitInfo.test_start ? "Test period" : "Train period";

      return {
        date: dateKey,
        actual: act ? act.actual_demand : null,
        forecast: Number(f.forecast.toFixed(1)),
        upper_bound: Number(f.upper_bound.toFixed(1)),
        lower_bound: Number(f.lower_bound.toFixed(1)),
        uncertainty_interval: [
          Number(f.lower_bound.toFixed(1)),
          Number(f.upper_bound.toFixed(1)),
        ],
        period,
      };
    });
  }, [forecast, actuals, splitInfo.test_start]);

  const boundaryInRange = useMemo(() => {
    if (chartData.length === 0) return null;
    const match = chartData.find((d) => d.date >= splitInfo.test_start);
    return match ? match.date : null;
  }, [chartData, splitInfo.test_start]);

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col justify-between gap-4 lg:flex-row lg:items-end">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Interactive Demand Forecast
          </h1>
          <p className="mt-1 text-sm text-slate-500">
            Compare Prophet point forecasts, 95% uncertainty bounds, and historical actuals across train/test periods
          </p>
        </div>

        {/* Controls */}
        <div className="flex flex-wrap items-end gap-3 rounded-xl border border-slate-200 bg-white p-3 shadow-sm">
          <div>
            <span className="mb-1 block text-xs font-semibold text-slate-600">Granularity</span>
            <div
              role="group"
              aria-label="Select forecast granularity"
              className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-0.5"
            >
              {["daily", "weekly"].map((g) => (
                <button
                  key={g}
                  type="button"
                  onClick={() => setGranularity(g)}
                  aria-pressed={granularity === g}
                  className={`rounded-md px-3 py-1.5 text-xs font-semibold capitalize transition ${
                    granularity === g
                      ? "bg-brand-600 text-white shadow-sm"
                      : "text-slate-600 hover:text-slate-900"
                  }`}
                >
                  {g}
                </button>
              ))}
            </div>
          </div>

          <div>
            <label htmlFor="forecast-start-date" className="mb-1 block text-xs font-semibold text-slate-600">
              Start Date
            </label>
            <input
              id="forecast-start-date"
              type="date"
              value={startDate}
              onChange={(e) => setStartDate(e.target.value)}
              className="rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs font-medium text-slate-800 focus:border-brand-600 focus:outline-none"
            />
          </div>

          <div>
            <label htmlFor="forecast-end-date" className="mb-1 block text-xs font-semibold text-slate-600">
              End Date
            </label>
            <input
              id="forecast-end-date"
              type="date"
              value={endDate}
              onChange={(e) => setEndDate(e.target.value)}
              className="rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs font-medium text-slate-800 focus:border-brand-600 focus:outline-none"
            />
          </div>
        </div>
      </div>

      {/* Period Legend Banner */}
      <div className="flex flex-wrap items-center gap-4 rounded-xl border border-slate-200 bg-white px-4 py-3 text-xs text-slate-600 shadow-sm">
        <div className="flex items-center gap-1.5">
          <CalendarRange className="h-4 w-4 text-brand-600" aria-hidden="true" />
          <span className="font-semibold text-slate-800">Split Boundary:</span>
        </div>
        <span className="inline-flex items-center gap-1.5 rounded-full bg-slate-100 px-2.5 py-0.5 font-medium text-slate-700">
          Train Period (&le; {splitInfo.train_end})
        </span>
        <span className="inline-flex items-center gap-1.5 rounded-full bg-brand-50 px-2.5 py-0.5 font-medium text-brand-700">
          Test Period (&ge; {splitInfo.test_start})
        </span>
        <span className="ml-auto flex items-center gap-1 text-slate-500">
          <Info className="h-3.5 w-3.5" aria-hidden="true" />
          Live Prophet inference via <code>GET /api/v1/forecast</code>
        </span>
      </div>

      {/* Content */}
      {loading ? (
        <LoadingState message={`Generating ${granularity} forecast for ${startDate} to ${endDate}...`} />
      ) : error ? (
        <ErrorState title="Forecast request failed" message={error} onRetry={fetchForecast} />
      ) : chartData.length === 0 ? (
        <EmptyState
          title="No forecast data returned"
          description="No points were generated for the selected granularity and date range."
        />
      ) : (
        <>
          <section
            aria-label="Forecast visualization chart"
            className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm"
          >
            <div className="h-96 w-full" role="img" aria-label="Demand forecast chart with actuals and uncertainty bounds">
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart data={chartData} margin={{ top: 15, right: 20, left: 10, bottom: 5 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="date" tick={{ fontSize: 11 }} minTickGap={20} />
                  <YAxis
                    tick={{ fontSize: 11 }}
                    tickFormatter={(v) => `${Math.round(v / 1000)}k`}
                    domain={["auto", "auto"]}
                  />
                  <Tooltip
                    formatter={(value, name) => {
                      if (Array.isArray(value)) {
                        return [`${formatMW(value[0])} – ${formatMW(value[1])}`, "Uncertainty Interval"];
                      }
                      return [formatMW(value), name];
                    }}
                    labelFormatter={(label, payload) => {
                      const period = payload?.[0]?.payload?.period || "";
                      return `${label} (${period})`;
                    }}
                  />
                  <Legend />
                  {boundaryInRange && (
                    <ReferenceLine
                      x={boundaryInRange}
                      stroke="#dc2626"
                      strokeDasharray="4 4"
                      strokeWidth={2}
                      label={{
                        value: "Train / Test Boundary",
                        position: "top",
                        fill: "#dc2626",
                        fontSize: 11,
                      }}
                    />
                  )}
                  <Area
                    type="monotone"
                    dataKey="uncertainty_interval"
                    name="Uncertainty Interval (95%)"
                    fill="#bae6fd"
                    stroke="none"
                    fillOpacity={0.4}
                  />
                  <Line
                    type="monotone"
                    dataKey="upper_bound"
                    name="Upper Uncertainty Bound"
                    stroke="#7dd3fc"
                    strokeWidth={1}
                    strokeDasharray="2 2"
                    dot={false}
                  />
                  <Line
                    type="monotone"
                    dataKey="lower_bound"
                    name="Lower Uncertainty Bound"
                    stroke="#38bdf8"
                    strokeWidth={1}
                    strokeDasharray="2 2"
                    dot={false}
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
                    name="Forecast (MW)"
                    stroke="#0284c7"
                    strokeWidth={2.5}
                    dot={false}
                  />
                </ComposedChart>
              </ResponsiveContainer>
            </div>
          </section>

          {/* Accessible Data Table Summary */}
          <section
            aria-label="Forecast data table"
            className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm"
          >
            <div className="border-b border-slate-200 px-5 py-3">
              <h2 className="text-sm font-semibold text-slate-900">
                Forecast Points ({chartData.length} periods)
              </h2>
            </div>
            <div className="max-h-80 overflow-x-auto">
              <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                <thead className="bg-slate-50 text-slate-600">
                  <tr>
                    <th scope="col" className="px-4 py-2.5 font-semibold">Date</th>
                    <th scope="col" className="px-4 py-2.5 font-semibold">Period</th>
                    <th scope="col" className="px-4 py-2.5 font-semibold">Actual (MW)</th>
                    <th scope="col" className="px-4 py-2.5 font-semibold">Forecast (MW)</th>
                    <th scope="col" className="px-4 py-2.5 font-semibold">Lower Bound</th>
                    <th scope="col" className="px-4 py-2.5 font-semibold">Upper Bound</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {chartData.slice(0, 60).map((row) => (
                    <tr key={row.date} className="hover:bg-slate-50">
                      <td className="px-4 py-2 font-medium text-slate-900">{row.date}</td>
                      <td className="px-4 py-2">
                        <span
                          className={`rounded-full px-2 py-0.5 text-[11px] font-medium ${
                            row.period === "Test period"
                              ? "bg-brand-50 text-brand-700"
                              : "bg-slate-100 text-slate-700"
                          }`}
                        >
                          {row.period}
                        </span>
                      </td>
                      <td className="px-4 py-2 text-slate-700">
                        {row.actual !== null ? formatMW(row.actual) : "—"}
                      </td>
                      <td className="px-4 py-2 font-semibold text-brand-700">
                        {formatMW(row.forecast)}
                      </td>
                      <td className="px-4 py-2 text-slate-600">{formatMW(row.lower_bound)}</td>
                      <td className="px-4 py-2 text-slate-600">{formatMW(row.upper_bound)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </div>
  );
}
