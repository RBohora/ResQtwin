import { useCallback, useEffect, useState } from "react";
import { ImageOverlay } from "react-leaflet";

async function readApiJson(response, fallbackMessage) {
  let data = {};
  try {
    data = await response.json();
  } catch {
    // A non-JSON response is reported with the fallback message.
  }
  if (!response.ok) {
    const detail = typeof data.detail === "string"
      ? data.detail
      : data.message || fallbackMessage;
    throw new Error(detail);
  }
  return data;
}

export function useFloodEvidence() {
  const [run, setRun] = useState(null);
  const [bounds, setBounds] = useState(null);
  const [error, setError] = useState("");
  const [emptyMessage, setEmptyMessage] = useState("");
  const [loading, setLoading] = useState(true);
  const [inputs, setInputs] = useState([]);
  const [inputsLoading, setInputsLoading] = useState(true);
  const [inputsError, setInputsError] = useState("");
  const [assessmentLoading, setAssessmentLoading] = useState(false);
  const [assessmentError, setAssessmentError] = useState("");

  const refresh = useCallback(async () => {
    setLoading(true);
    setError("");
    setEmptyMessage("");

    try {
      const latestResponse = await fetch("/api/v1/flood-intelligence/latest", {
        cache: "no-store",
      });

      if (latestResponse.status === 404) {
        setRun(null);
        setBounds(null);
        setEmptyMessage("No saved inference yet. Select a Sentinel-1 input and run an assessment.");
        return null;
      }

      const data = await readApiJson(latestResponse, "Flood data unavailable");
      const probabilityResponse = await fetch(
        `/api/v1/flood-intelligence/raster/${data.run_id}/probability.png`,
        { cache: "no-store" }
      );
      if (!probabilityResponse.ok) {
        throw new Error("Could not load the probability raster footprint.");
      }

      const headers = probabilityResponse.headers;
      const west = Number(headers.get("X-Raster-West"));
      const south = Number(headers.get("X-Raster-South"));
      const east = Number(headers.get("X-Raster-East"));
      const north = Number(headers.get("X-Raster-North"));
      if (![west, south, east, north].every(Number.isFinite)) {
        throw new Error("The raster response did not include valid geographic bounds.");
      }

      setRun(data);
      setBounds([[south, west], [north, east]]);
      return data;
    } catch (err) {
      setError(err.message || "Unable to load flood evidence.");
      // Keep the last successfully loaded map and outputs visible during a
      // temporary refresh failure; the status message still reports the error.
      return null;
    } finally {
      setLoading(false);
    }
  }, []);

  const loadInputs = useCallback(async () => {
    setInputsLoading(true);
    setInputsError("");
    try {
      const response = await fetch("/api/v1/ai/inputs", { cache: "no-store" });
      const data = await readApiJson(response, "Could not list Sentinel-1 inputs.");
      setInputs(Array.isArray(data.inputs) ? data.inputs : []);
    } catch (err) {
      setInputs([]);
      setInputsError(err.message || "Could not list Sentinel-1 inputs.");
    } finally {
      setInputsLoading(false);
    }
  }, []);

  const runAssessment = useCallback(async (payload) => {
    setAssessmentLoading(true);
    setAssessmentError("");
    try {
      const response = await fetch("/api/v1/ai/assess-flood-risk", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const result = await readApiJson(response, "Flood assessment failed.");
      const refreshedRun = await refresh();
      const completedRunId = result?.satellite_inference?.run_id || result?.run_id;
      if (!refreshedRun?.run_id) {
        throw new Error("Assessment completed, but its map artifacts could not be loaded. Use Refresh latest to retry.");
      }
      if (completedRunId && refreshedRun.run_id !== completedRunId) {
        throw new Error("Assessment completed, but the latest map still points to a different run. Use Refresh latest to retry.");
      }
      return result;
    } catch (err) {
      const message = err.message || "Flood assessment failed.";
      setAssessmentError(message);
      throw err;
    } finally {
      setAssessmentLoading(false);
    }
  }, [refresh]);

  useEffect(() => {
    refresh();
    loadInputs();
  }, [refresh, loadInputs]);

  return {
    run,
    bounds,
    error,
    emptyMessage,
    loading,
    refresh,
    inputs,
    inputsLoading,
    inputsError,
    assessmentLoading,
    assessmentError,
    runAssessment,
    reloadInputs: loadInputs,
  };
}

export function FloodEvidenceOverlay({
  run,
  bounds,
  layer = "probability",
  opacity = 0.55,
  visible = true,
}) {
  if (!visible || !bounds || !run?.run_id || !run?.layers?.[layer]) {
    return null;
  }

  const url = `/api/v1/flood-intelligence/raster/${run.run_id}/${layer}.png`;
  return (
    <ImageOverlay
      key={`${run.run_id}-${layer}`}
      url={url}
      bounds={bounds}
      opacity={opacity}
    />
  );
}
