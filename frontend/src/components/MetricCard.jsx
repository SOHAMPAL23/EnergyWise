import React from "react";

export default function MetricCard({ label, value, subtitle, icon: Icon, badge }) {
  return (
    <article className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm transition hover:border-slate-300">
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
            {label}
          </p>
          <p className="mt-2 text-2xl font-bold text-slate-900">{value}</p>
        </div>
        {Icon && (
          <div className="rounded-lg bg-brand-50 p-2.5 text-brand-600" aria-hidden="true">
            <Icon className="h-5 w-5" />
          </div>
        )}
      </div>
      {(subtitle || badge) && (
        <div className="mt-3 flex items-center justify-between gap-2 text-xs text-slate-500">
          <span>{subtitle}</span>
          {badge && (
            <span className="rounded-full bg-slate-100 px-2.5 py-0.5 font-medium text-slate-700">
              {badge}
            </span>
          )}
        </div>
      )}
    </article>
  );
}
