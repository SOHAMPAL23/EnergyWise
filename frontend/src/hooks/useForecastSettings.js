import { useCallback, useState } from "react";

const SETTINGS_KEY = "energywise_preferences";

const DEFAULT_PREFS = {
  granularity: "daily",
  sensitivity: 1.0,
  region: "DE (Germany - ENTSO-E)",
};

function readPrefs() {
  try {
    const raw = localStorage.getItem(SETTINGS_KEY);
    return raw ? { ...DEFAULT_PREFS, ...JSON.parse(raw) } : DEFAULT_PREFS;
  } catch {
    return DEFAULT_PREFS;
  }
}

export function useForecastSettings() {
  const [prefs, setPrefs] = useState(readPrefs);

  const updatePrefs = useCallback((patch) => {
    setPrefs((prev) => {
      const next = { ...prev, ...patch };
      try {
        localStorage.setItem(SETTINGS_KEY, JSON.stringify(next));
      } catch {
        // ignore storage failures
      }
      return next;
    });
  }, []);

  return {
    granularity: prefs.granularity,
    sensitivity: prefs.sensitivity,
    region: prefs.region,
    setGranularity: (granularity) => updatePrefs({ granularity }),
    setSensitivity: (sensitivity) => updatePrefs({ sensitivity }),
    updatePrefs,
  };
}
