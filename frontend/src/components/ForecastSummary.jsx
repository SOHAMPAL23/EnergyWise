import React from "react";
import { TrendingUp } from "lucide-react";
import { formatMW } from "../utils/formatters";

export default function ForecastSummary({ points = [], granularity }) {
  if (!points || points.length === 0) {
    return (
      <section
        aria-label="Forecast Summary"
        className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm"
      >
        <h2 className="text-base font-semibold text-slate-900">Forecast Summary</h2>
        <p className="mt-2 text-sm text-slate-500">No forecast points loaded for this window.</p>
      </section>
    );
  }

  const vals = points.map((p) => Number(p.forecast));
  const avg = vals.reduce((a, b) => a + b, 0) / vals.length;
  const min = Math.min(...vals);
  const max = Math.max(...vals);
  const latest = points[points.length - 1];

  return (
    <section
      aria-label="Forecast Summary"
      className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm"
    >
      <div className="flex items-center gap-2">
        <TrendingUp className="h-5 w-5 text-brand-600" aria-hidden="true" />
        <h2 className="text-base font-semibold text-slate-900">Forecast Summary</h2>
      </div>

      <dl className="mt-4 grid grid-cols-2 gap-3 text-sm">
        <div>
          <dt className="text-xs text-slate-500">Mean Load ({granularity})</dt>
          <dd className="font-semibold text-slate-900">{formatMW(avg)}</dd>
        </div>
        <div>
          <dt className="text-xs text-slate-500">Peak Forecast</dt>
          <dd className="font-semibold text-slate-900">{formatMW(max)}</dd>
        </div>
        <div>
          <dt className="text-xs text-slate-500">Minimum Forecast</dt>
          <dd className="font-medium text-slate-800">{formatMW(min)}</dd>
        </div>
        <div>
          <dt className="text-xs text-slate-500">Latest Uncertainty Band</dt>
          <dd className="font-medium text-slate-800">
            {formatMW(latest.lower_bound)} – {formatMW(latest.upper_bound)}
          </dd>
        </div>
      </dl>
    </section>
  );
}
