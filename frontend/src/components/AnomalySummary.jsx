import React from "react";
import { ShieldAlert, ArrowUpRight, ArrowDownRight, CheckCircle } from "lucide-react";

export default function AnomalySummary({ summary, sensitivity = 1.0 }) {
  const spikes = summary?.n_spike_anomaly ?? 0;
  const drops = summary?.n_drop_anomaly ?? 0;
  const normal = summary?.n_normal ?? 0;
  const totalAlerts = spikes + drops;

  return (
    <section
      aria-label="Anomaly Summary"
      className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm"
    >
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <ShieldAlert className="h-5 w-5 text-amber-600" aria-hidden="true" />
          <h2 className="text-base font-semibold text-slate-900">Anomaly Signals</h2>
        </div>
        <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-xs font-medium text-slate-700">
          Sensitivity {sensitivity}x
        </span>
      </div>

      <div className="mt-4 grid grid-cols-3 gap-2 text-center">
        <div className="rounded-lg bg-rose-50 p-2.5">
          <div className="flex items-center justify-center gap-1 text-xs font-semibold text-rose-800">
            <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
            <span>SPIKE</span>
          </div>
          <p className="mt-1 text-lg font-bold text-rose-900">{spikes}</p>
        </div>
        <div className="rounded-lg bg-amber-50 p-2.5">
          <div className="flex items-center justify-center gap-1 text-xs font-semibold text-amber-800">
            <ArrowDownRight className="h-3.5 w-3.5" aria-hidden="true" />
            <span>DROP</span>
          </div>
          <p className="mt-1 text-lg font-bold text-amber-900">{drops}</p>
        </div>
        <div className="rounded-lg bg-emerald-50 p-2.5">
          <div className="flex items-center justify-center gap-1 text-xs font-semibold text-emerald-800">
            <CheckCircle className="h-3.5 w-3.5" aria-hidden="true" />
            <span>NORMAL</span>
          </div>
          <p className="mt-1 text-lg font-bold text-emerald-900">{normal}</p>
        </div>
      </div>

      <p className="mt-3 text-xs text-slate-500">
        Total flagged periods: <strong>{totalAlerts}</strong> ({summary?.alert_rate_pct ?? 0}%).
        Anomalies are investigation signals and are not proof of abnormal behavior.
      </p>
    </section>
  );
}
