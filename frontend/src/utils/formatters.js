/**
 * Formatting and HTTP error normalization helpers.
 */

export function formatMW(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "—";
  }
  return `${Number(value).toLocaleString("en-US", {
    maximumFractionDigits: 1,
  })} MW`;
}

export function formatNumber(value, decimals = 1) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "—";
  }
  return Number(value).toLocaleString("en-US", {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
}

export function formatDateShort(isoStr) {
  if (!isoStr) return "—";
  return String(isoStr).slice(0, 10);
}

export function formatDateTime(isoStr) {
  if (!isoStr) return "—";
  const d = new Date(isoStr);
  if (Number.isNaN(d.getTime())) return String(isoStr);
  return d.toLocaleString("en-US", {
    year: "numeric",
    month: "short",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });
}

/**
 * Translate Axios/HTTP errors (401, 403, 422, 500, 503, network) into readable UI messages.
 */
export function extractApiErrorMessage(err, fallback = "An unexpected error occurred.") {
  if (!err) return fallback;

  const status = err.response?.status;
  const detail = err.response?.data?.detail;

  if (status === 401) {
    return typeof detail === "string"
      ? detail
      : "Your session has expired or credentials are invalid. Please sign in.";
  }
  if (status === 403) {
    return typeof detail === "string"
      ? detail
      : "You do not have permission to perform this action.";
  }
  if (status === 422) {
    if (Array.isArray(detail) && detail.length > 0) {
      return detail.map((d) => d.msg || JSON.stringify(d)).join("; ");
    }
    return typeof detail === "string" ? detail : "Invalid request parameters.";
  }
  if (status === 503) {
    return typeof detail === "string"
      ? detail
      : "Forecasting model service is temporarily unavailable (503).";
  }
  if (status >= 500) {
    return typeof detail === "string"
      ? detail
      : "Server error occurred while processing the request (500).";
  }

  if (typeof detail === "string") return detail;
  if (err.message) return err.message;
  return fallback;
}
