import React from "react";
import { Inbox } from "lucide-react";

export default function EmptyState({
  title = "No data available",
  description = "Adjust your filters or date range and try again.",
}) {
  return (
    <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-slate-300 bg-white p-10 text-center">
      <Inbox className="h-9 w-9 text-slate-400" aria-hidden="true" />
      <h3 className="mt-3 text-base font-semibold text-slate-800">{title}</h3>
      <p className="mt-1 max-w-md text-sm text-slate-500">{description}</p>
    </div>
  );
}
