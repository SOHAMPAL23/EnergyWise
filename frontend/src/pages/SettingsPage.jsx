import React, { useCallback, useEffect, useState } from "react";
import { CheckCircle2, Loader2, RefreshCw, Shield, Sliders } from "lucide-react";
import ErrorState from "../components/ErrorState";
import LoadingState from "../components/LoadingState";
import { useAuth } from "../context/AuthContext";
import { useForecastSettings } from "../hooks/useForecastSettings";
import energyApi from "../services/energyApi";
import { extractApiErrorMessage, formatDateTime } from "../utils/formatters";

export default function SettingsPage() {
  const { isAdmin, user } = useAuth();
  const { granularity, setGranularity, sensitivity, setSensitivity, region } = useForecastSettings();

  const [metrics, setMetrics] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const [retraining, setRetraining] = useState(false);
  const [retrainResult, setRetrainResult] = useState(null);
  const [retrainError, setRetrainError] = useState("");

  const loadSettingsData = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const res = await energyApi.getMetrics({ granularity });
      setMetrics(res);
    } catch (err) {
      setError(extractApiErrorMessage(err, "Unable to load model configuration."));
    } finally {
      setLoading(false);
    }
  }, [granularity]);

  useEffect(() => {
    loadSettingsData();
  }, [loadSettingsData]);

  const handleRetrain = async () => {
    setRetraining(true);
    setRetrainError("");
    setRetrainResult(null);
    try {
      const res = await energyApi.retrainModel({ granularity });
      setRetrainResult(res);
      // Refresh metrics after retraining
      await loadSettingsData();
    } catch (err) {
      setRetrainError(extractApiErrorMessage(err, "Model retraining failed."));
    } finally {
      setRetraining(false);
    }
  };

  if (loading && !metrics) {
    return <LoadingState message="Loading system settings..." />;
  }

  if (error && !metrics) {
    return <ErrorState title="Settings unavailable" message={error} onRetry={loadSettingsData} />;
  }

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-slate-900">
          Model &amp; System Settings
        </h1>
        <p className="mt-1 text-sm text-slate-500">
          Active configuration, dataset metadata, anomaly sensitivity, and authorized model operations
        </p>
      </div>

      {/* Configuration Summary */}
      <section aria-label="Active Model Configuration" className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
        <div className="mb-4 flex items-center gap-2">
          <Sliders className="h-5 w-5 text-brand-600" aria-hidden="true" />
          <h2 className="text-base font-semibold text-slate-900">Active Configuration</h2>
        </div>

        <dl className="grid grid-cols-1 gap-4 text-sm sm:grid-cols-2 lg:grid-cols-3">
          <div className="rounded-lg bg-slate-50 p-3.5">
            <dt className="text-xs text-slate-500">Current Model Version</dt>
            <dd className="mt-1 font-semibold text-slate-900">
              {retrainResult?.updated_model_version || metrics?.model_version || "v2"}
            </dd>
          </div>
          <div className="rounded-lg bg-slate-50 p-3.5">
            <dt className="text-xs text-slate-500">Granularity</dt>
            <dd className="mt-1 font-semibold capitalize text-slate-900">{granularity}</dd>
          </div>
          <div className="rounded-lg bg-slate-50 p-3.5">
            <dt className="text-xs text-slate-500">Last Training Time</dt>
            <dd className="mt-1 font-semibold text-slate-900">
              {formatDateTime(retrainResult?.timestamp || metrics?.trained_at)}
            </dd>
          </div>
          <div className="rounded-lg bg-slate-50 p-3.5">
            <dt className="text-xs text-slate-500">Dataset Version</dt>
            <dd className="mt-1 font-semibold text-slate-900">
              OPSD {metrics?.dataset_version || "2020-10-06"}
            </dd>
          </div>
          <div className="rounded-lg bg-slate-50 p-3.5">
            <dt className="text-xs text-slate-500">Selected Region</dt>
            <dd className="mt-1 font-semibold text-slate-900">{region}</dd>
          </div>
          <div className="rounded-lg bg-slate-50 p-3.5">
            <dt className="text-xs text-slate-500">Anomaly Sensitivity</dt>
            <dd className="mt-1 font-semibold text-slate-900">{sensitivity}x</dd>
          </div>
        </dl>

        {/* Interactive Preferences */}
        <div className="mt-6 grid grid-cols-1 gap-4 border-t border-slate-200 pt-5 sm:grid-cols-2">
          <div>
            <label htmlFor="settings-granularity" className="block text-xs font-semibold text-slate-700">
              Default Granularity
            </label>
            <select
              id="settings-granularity"
              value={granularity}
              onChange={(e) => setGranularity(e.target.value)}
              className="mt-1.5 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900"
            >
              <option value="daily">Daily</option>
              <option value="weekly">Weekly</option>
            </select>
          </div>

          <div>
            <label htmlFor="settings-sensitivity" className="block text-xs font-semibold text-slate-700">
              Default Anomaly Sensitivity
            </label>
            <select
              id="settings-sensitivity"
              value={sensitivity}
              onChange={(e) => setSensitivity(Number(e.target.value))}
              className="mt-1.5 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900"
            >
              <option value={0.5}>0.5x</option>
              <option value={1.0}>1.0x (Default 95%)</option>
              <option value={1.5}>1.5x</option>
              <option value={2.0}>2.0x</option>
              <option value={2.5}>2.5x</option>
            </select>
          </div>
        </div>
      </section>

      {/* Admin-only Retraining Controls */}
      {isAdmin && (
        <section
          aria-label="Administrator Model Retraining"
          className="rounded-xl border border-brand-200 bg-brand-50/40 p-6 shadow-sm"
        >
          <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
            <div>
              <div className="flex items-center gap-2">
                <Shield className="h-5 w-5 text-brand-700" aria-hidden="true" />
                <h2 className="text-base font-semibold text-slate-900">
                  Administrator Controls
                </h2>
              </div>
              <p className="mt-1 text-sm text-slate-600">
                Trigger a training-only Prophet model refit for <strong>{granularity}</strong> demand.
                Authorized for <code>ADMIN</code> role ({user?.username}).
              </p>
            </div>

            <button
              type="button"
              onClick={handleRetrain}
              disabled={retraining}
              className="inline-flex items-center justify-center gap-2 rounded-lg bg-brand-600 px-4 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-brand-700 disabled:cursor-not-allowed disabled:opacity-60"
            >
              {retraining ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                  <span>Retraining...</span>
                </>
              ) : (
                <>
                  <RefreshCw className="h-4 w-4" aria-hidden="true" />
                  <span>Retrain Model</span>
                </>
              )}
            </button>
          </div>

          {retrainError && (
            <div role="alert" className="mt-4 rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-800">
              {retrainError}
            </div>
          )}

          {retrainResult && (
            <div
              role="status"
              className="mt-4 rounded-lg border border-emerald-200 bg-emerald-50 p-4 text-sm text-emerald-900"
            >
              <div className="flex items-center gap-2 font-semibold">
                <CheckCircle2 className="h-4 w-4 text-emerald-700" aria-hidden="true" />
                <span>Retraining {retrainResult.success ? "Succeeded" : "Failed"}</span>
              </div>
              <dl className="mt-2 grid grid-cols-1 gap-2 text-xs sm:grid-cols-3">
                <div>
                  <dt className="text-emerald-700">Training Run ID</dt>
                  <dd className="font-mono font-semibold">{retrainResult.run_id}</dd>
                </div>
                <div>
                  <dt className="text-emerald-700">Status</dt>
                  <dd className="font-semibold uppercase">{retrainResult.status}</dd>
                </div>
                <div>
                  <dt className="text-emerald-700">Updated Model Version</dt>
                  <dd className="font-semibold">{retrainResult.updated_model_version}</dd>
                </div>
              </dl>
            </div>
          )}
        </section>
      )}
    </div>
  );
}
