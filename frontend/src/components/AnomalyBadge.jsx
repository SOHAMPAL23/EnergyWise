import React from "react";
import { ArrowUpRight, ArrowDownRight, CheckCircle2 } from "lucide-react";

/**
 * Accessible anomaly classification badge.
 * Never relies on color alone — always pairs an icon and explicit text label.
 */
export default function AnomalyBadge({ classification }) {
  if (classification === "SPIKE_ANOMALY" || classification === "SPIKE") {
    return (
      <span className="inline-flex items-center gap-1 rounded-full border border-rose-200 bg-rose-50 px-2.5 py-0.5 text-xs font-semibold text-rose-800">
        <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
        <span>SPIKE</span>
      </span>
    );
  }

  if (classification === "DROP_ANOMALY" || classification === "DROP") {
    return (
      <span className="inline-flex items-center gap-1 rounded-full border border-amber-200 bg-amber-50 px-2.5 py-0.5 text-xs font-semibold text-amber-900">
        <ArrowDownRight className="h-3.5 w-3.5" aria-hidden="true" />
        <span>DROP</span>
      </span>
    );
  }

  return (
    <span className="inline-flex items-center gap-1 rounded-full border border-emerald-200 bg-emerald-50 px-2.5 py-0.5 text-xs font-semibold text-emerald-800">
      <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
      <span>NORMAL</span>
    </span>
  );
}
