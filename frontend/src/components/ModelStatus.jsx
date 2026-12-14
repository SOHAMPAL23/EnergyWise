import React from "react";
import { CheckCircle2, AlertCircle, Cpu } from "lucide-react";
import { formatDateTime } from "../utils/formatters";

export default function ModelStatus({ granularity, metrics, health }) {
  const modelHealth = health?.models?.[granularity];
  const isAvailable = modelHealth ? modelHealth.available : true;

  return (
    <section
      aria-label="Model Status"
      className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm"
    >
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <Cpu className="h-5 w-5 text-brand-600" aria-hidden="true" />
          <h2 className="text-base font-semibold text-slate-900">Model Status</h2>
        </div>
        <span
          className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-semibold ${
            isAvailable
              ? "bg-emerald-50 text-emerald-700"
              : "bg-amber-50 text-amber-800"
          }`}
        >
          {isAvailable ? (
            <>
              <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Online</span>
            </>
          ) : (
            <>
              <AlertCircle className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Degraded</span>
            </>
          )}
        </span>
      </div>

      <dl className="mt-4 grid grid-cols-2 gap-3 text-sm">
        <div>
          <dt className="text-xs text-slate-500">Granularity</dt>
          <dd className="font-semibold capitalize text-slate-900">{granularity}</dd>
        </div>
        <div>
          <dt className="text-xs text-slate-500">Model Version</dt>
          <dd className="font-semibold text-slate-900">
            {metrics?.model_version || modelHealth?.model_version || "v2"}
          </dd>
        </div>
        <div>
          <dt className="text-xs text-slate-500">Last Trained</dt>
          <dd className="font-medium text-slate-800">
            {formatDateTime(metrics?.trained_at || modelHealth?.trained_on)}
          </dd>
        </div>
        <div>
          <dt className="text-xs text-slate-500">Region / Dataset</dt>
          <dd className="font-medium text-slate-800">
            {metrics?.region || "DE"} ({metrics?.dataset_version || "2020-10-06"})
          </dd>
        </div>
      </dl>
    </section>
  );
}
