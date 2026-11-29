import React, { useEffect, useMemo, useState } from "react";
import {
  ImageOverlay,
  MapContainer,
  TileLayer,
  useMap,
} from "react-leaflet";
import "leaflet/dist/leaflet.css";
import "./FloodAnalysis.css";

const CHENNAI = {
  latitude: 13.0827,
  longitude: 80.2707,
  locationId: "chennai_gcc",
};

function FitRaster({ bounds }) {
  const map = useMap();
  React.useEffect(() => {
    if (bounds) map.fitBounds(bounds, { padding: [28, 28] });
  }, [map, bounds]);
  return null;
}

const layerDefinitions = {
  probability: {
    label: "Satellite Flood Probability",
    short: "Probability",
    icon: "◉",
    summary: "Satellite model probability for flood-class pixels.",
    ramp: "probability",
    legend: ["Lower model output", "Higher model output"],
  },
  mask: {
    label: "Binary Flood Mask",
    short: "Flood mask",
    icon: "▧",
    summary: "Areas classified as flood by the selected threshold.",
    ramp: "mask",
    legend: ["Non-flood / background", "U-Net flood class"],
  },
  entropy: {
    label: "Model Uncertainty",
    short: "Entropy",
    icon: "◌",
    summary: "Highlights areas where the model output is less certain.",
    ramp: "entropy",
    legend: ["Lower entropy", "Higher entropy"],
  },
  confidence: {
    label: "Confidence Indicator",
    short: "Confidence",
    icon: "✳",
    summary: "Relative confidence indicator based on model score separation.",
    ramp: "confidence",
    legend: ["Lower proxy value", "Higher proxy value"],
  },
};

function displayValue(value, fallback = "—") {
  if (value === null || value === undefined || value === "") return fallback;
  return String(value);
}

function formatTimestamp(value) {
  if (!value) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);
  return date.toLocaleString(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function formatNumber(value, digits = 2) {
  const number = Number(value);
  return Number.isFinite(number) ? number.toLocaleString(undefined, { maximumFractionDigits: digits }) : "—";
}

function StatusPill({ status }) {
  const normalized = String(status || "unavailable").toLowerCase();
  const tone = normalized.includes("both") || normalized === "available" || normalized === "success"
    ? "good"
    : normalized.includes("unavailable") || normalized.includes("failed") || normalized === "insufficient_data"
      ? "bad"
      : "neutral";
  return <span className={`fa2-status-pill ${tone}`}>{String(status || "not available").replaceAll("_", " ")}</span>;
}

export default function FloodAnalysis({ evidence }) {
  const {
    run,
    bounds,
    error,
    emptyMessage,
    loading,
    refresh,
    inputs = [],
    inputsLoading,
    inputsError,
    assessmentLoading,
    assessmentError,
    runAssessment,
  } = evidence || {};

  const [layer, setLayer] = useState("probability");
  const [opacity, setOpacity] = useState(0.62);
  const threshold = 0.8; // Matches the supplied Fusion 1.2 context handoff.
  const [selectedInput, setSelectedInput] = useState("");
  const [actionMessage, setActionMessage] = useState("");
  const [actionError, setActionError] = useState("");
  const modelInputs = inputs.filter((item) => item.model_compatible);

  useEffect(() => {
    if (modelInputs.length && !modelInputs.some((item) => item.filename === selectedInput)) {
      setSelectedInput(modelInputs[0].filename);
    }
  }, [modelInputs, selectedInput]);

  const selectedLayer = layerDefinitions[layer] || layerDefinitions.probability;
  const imageUrl = useMemo(() => (
    run?.run_id
      ? `/api/v1/flood-intelligence/raster/${run.run_id}/${layer}.png`
      : null
  ), [run?.run_id, layer]);

  const coreLayerCount = ["probability", "mask", "entropy", "confidence"]
    .filter((key) => Boolean(run?.layers?.[key])).length;
  const fusion = run?.fusion || {};
  const satellite = fusion?.satellite_inundation || {};
  const environmental = run?.environmental_assessment || fusion?.environmental_risk || {};
  const weather = run?.weather_source_metadata || {};
  const context = fusion?.spatial_context || {};
  const contextClassCounts = context?.class_counts || {};

  const handleRunAssessment = async (event) => {
    event.preventDefault();
    setActionMessage("");
    setActionError("");
    if (!selectedInput) {
      setActionError("No Chennai satellite scene is available to start the assessment.");
      return;
    }
    try {
      const result = await runAssessment({
        input_raster: selectedInput,
        latitude: CHENNAI.latitude,
        longitude: CHENNAI.longitude,
        threshold,
        location_id: CHENNAI.locationId,
      });
      setActionMessage(
        result?.spatial_prediction?.status === "available"
          ? "Assessment complete. Chennai flood layers and the 1h, 3h and 6h rainfall outlooks are updated."
          : "Assessment complete. Flood layers are updated; the latest rainfall outlook is retained."
      );
      setLayer("probability");
    } catch {
      setActionError("The assessment could not be completed. Please try again.");
    }
  };

  return (
    <div className="flood-analysis-page fa2-page">
      <header className="fa2-heading">
        <div className="fa2-heading-copy">
          <div className="fa2-kicker">
            <span className="fa2-kicker-dot" />
            CHENNAI · FLOOD INTELLIGENCE
          </div>
          <h1>Flood Analysis</h1>
          <p>Review Chennai flood indicators, rainfall outlooks, uncertainty and response-ready map layers.</p>
        </div>
        <div className="fa2-heading-actions">
          <div className={`fa2-run-status ${run?.assessment_available ? "is-ready" : ""}`}>
            <span className="fa2-status-dot" />
            <div>
              <strong>{loading ? "Updating assessment" : run?.assessment_available ? "Assessment complete" : run ? "Assessment available" : "Ready for assessment"}</strong>
              <small>{run?.assessment_timestamp ? `Updated ${formatTimestamp(run.assessment_timestamp)}` : "Greater Chennai Corporation"}</small>
            </div>
          </div>
          <button className="fa2-refresh-button" type="button" onClick={refresh} disabled={loading}>
            <span aria-hidden="true">↻</span>
            {loading ? "Refreshing…" : "Refresh latest"}
          </button>
        </div>
      </header>

      <form className="fa2-run-form" onSubmit={handleRunAssessment}>
        <div className="fa2-form-heading">
          <div>
            <span className="fa2-section-kicker">NEW ASSESSMENT</span>
            <h2>Run flood assessment</h2>
            <p>Generate the latest Chennai assessment and refresh the rainfall outlook.</p>
          </div>
          <span className="fa2-location-tag">Chennai · GCC study area</span>
        </div>

        <div className="fa2-form-grid">
          <label className="fa2-form-field">
            <span>Satellite scene</span>
            <select value={selectedInput} onChange={(event) => setSelectedInput(event.target.value)} disabled={inputsLoading || !modelInputs.length}>
              {modelInputs.length ? modelInputs.map((item) => (
                <option key={item.filename} value={item.filename}>{`Chennai Sentinel-1 scene${item.filename.match(/20\d{2}/)?.[0] ? ` · ${item.filename.match(/20\d{2}/)[0]}` : ""}`}</option>
              )) : <option value="">No compatible Sentinel-1 input</option>}
            </select>
            <small>
              {inputsLoading ? "Loading available scenes…" : `${modelInputs.length} satellite scene${modelInputs.length === 1 ? "" : "s"} available for Chennai`}
            </small>
          </label>

          <div className="fa2-form-field fa2-threshold-field">
            <span>Study area</span>
            <div className="fa2-fixed-threshold">Greater Chennai</div>
            <small>Rainfall outlooks · 1h · 3h · 6h</small>
          </div>

          <div className="fa2-form-action">
            <button className="fa2-run-button" type="submit" disabled={assessmentLoading || inputsLoading || !modelInputs.length || !runAssessment}>
              {assessmentLoading ? <><span className="fa2-button-spinner" /> Updating flood outlook…</> : "Run Chennai assessment"}
            </button>
            <small>Satellite analysis · rainfall forecast · spatial layers</small>
          </div>
        </div>

        {(inputsError || modelInputs.length === 0) && !inputsLoading && (
          <div className="fa2-inline-message warning">{inputsError ? "Chennai satellite scenes could not be loaded. Refresh to try again." : "No Chennai satellite scene is available right now."}</div>
        )}
        {(assessmentError || actionError) && (
          <div className="fa2-inline-message error" role="alert">{assessmentError || actionError}</div>
        )}
        {actionMessage && <div className="fa2-inline-message success">{actionMessage}</div>}
      </form>

      {(error || emptyMessage) && !run && (
        <div className="fa2-alert fa2-alert-info" role="status">
          <strong>{error ? "Assessment update" : "Ready for your first assessment"}</strong>
          <span>{error ? "Chennai flood layers could not be loaded. Refresh to try again." : emptyMessage}</span>
        </div>
      )}
      {error && run && (
        <div className="fa2-alert fa2-alert-info" role="status">
          <strong>Update issue</strong>
          <span>Flood layers could not be refreshed. Your previous map remains available.</span>
        </div>
      )}

      <section className="fa2-summary-banner">
        <div>
          <span className="fa2-section-kicker">ASSESSMENT OVERVIEW</span>
          <h2>{run?.assessment_available ? "Chennai flood assessment" : run ? "Latest assessment" : "Explore Chennai flood intelligence"}</h2>
          <p>Satellite flood indicators and rainfall outlooks for the Greater Chennai area.</p>
        </div>
        <div className="fa2-summary-status">
          <StatusPill status={run?.assessment_available ? "Complete" : run ? "Satellite ready" : "Ready"} />
          <small>{run?.assessment_timestamp ? formatTimestamp(run.assessment_timestamp) : "Greater Chennai Corporation"}</small>
        </div>
      </section>
      <section className="fa2-metadata-grid" aria-label="Chennai flood assessment summary">
        <article className="fa2-metadata-card">
          <span>ASSESSMENT UPDATED</span>
          <strong className="fa2-timestamp">{formatTimestamp(run?.assessment_timestamp || run?.inference_timestamp)}</strong>
          <small>Greater Chennai Corporation</small>
        </article>
        <article className="fa2-metadata-card">
          <span>SATELLITE INDICATORS</span>
          <strong>{satellite.flooded_pixel_count == null ? "Ready" : formatNumber(satellite.flooded_pixel_count, 0)}</strong>
          <small>Flood-class pixels identified</small>
        </article>
        <article className="fa2-metadata-card">
          <span>RAINFALL OUTLOOK</span>
          <strong>{displayValue(environmental.risk_category, "Available")}</strong>
          <small>Open-Meteo · Chennai forecast</small>
        </article>
        <article className="fa2-metadata-card">
          <span>CORE MAP LAYERS</span>
          <strong>{coreLayerCount} / 4</strong>
          <small>Probability · mask · uncertainty · confidence</small>
        </article>
      </section>

      <section className="fa2-section-heading">
        <div>
          <span className="fa2-section-kicker">FLOOD MAP OUTPUTS</span>
          <h2>Flood map layers</h2>
          <p>Explore probability, flood mask, uncertainty and confidence maps.</p>
        </div>
        <div className="fa2-map-location">13.08° N · 80.27° E · CHENNAI, TAMIL NADU</div>
      </section>

      <section className="fa2-map-layout">
        <aside className="fa2-layer-panel">
          <div className="fa2-panel-kicker">MAP LAYERS</div>
          <h3>Raster layers</h3>
          <p className="fa2-panel-intro">Select a layer to view it on the Chennai map.</p>
          {Object.entries(layerDefinitions).filter(([key]) => run?.layers?.[key]).map(([key, definition]) => {
            const available = Boolean(run?.layers?.[key]);
            const selected = layer === key;
            return (
              <button
                key={key}
                type="button"
                className={`fa2-layer-button ${selected ? "is-selected" : ""} ${!available ? "is-unavailable" : ""}`}
                disabled={!available}
                onClick={() => setLayer(key)}
                title={available ? definition.summary : "This artifact is not available for the latest run"}
              >
                <span className={`fa2-layer-icon fa2-${key}`}>{definition.icon}</span>
                <span className="fa2-layer-copy">
                  <strong>{definition.label}</strong>
                    <small>Select to view</small>
                </span>
                <span className={`fa2-layer-state ${available ? "available" : "unavailable"}`}>{available ? "●" : "—"}</span>
              </button>
            );
          })}
          <div className="fa2-layer-count">
            <span>Core outputs</span>
            <strong>{coreLayerCount} / 4</strong>
          </div>
        </aside>

        <div className="fa2-map-card">
          <div className="fa2-map-toolbar">
            <div>
              <span className="fa2-map-toolbar-label">CURRENT LAYER</span>
              <strong>{selectedLayer.label}</strong>
            </div>
            <label className="fa2-opacity-control">
              <span>Opacity <strong>{Math.round(opacity * 100)}%</strong></span>
              <input type="range" min="0.1" max="1" step="0.05" value={opacity} onChange={(event) => setOpacity(Number(event.target.value))} aria-label="Raster overlay opacity" />
            </label>
          </div>

          <div className="fa2-map-container">
            <MapContainer center={[13.0827, 80.2707]} zoom={10} className="fa2-leaflet-map" scrollWheelZoom>
              <TileLayer attribution="&copy; OpenStreetMap contributors" url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png" />
              <FitRaster bounds={bounds} />
              {imageUrl && bounds && run?.layers?.[layer] && (
                <ImageOverlay key={`${run.run_id}-${layer}`} url={imageUrl} bounds={bounds} opacity={opacity} />
              )}
            </MapContainer>
            {(!run || !bounds || !run?.layers?.[layer]) && (
              <div className="fa2-map-empty">
                <div className="fa2-empty-symbol">⌖</div>
                <strong>{loading ? "Loading assessment map" : "Assessment map"}</strong>
                <span>{loading ? "Preparing the latest spatial outputs." : "Run an assessment to explore its raster layers."}</span>
              </div>
            )}
          </div>

          <div className="fa2-map-footer">
            <span>GREATER CHENNAI CORPORATION</span>
            <span>{run?.assessment_timestamp ? `UPDATED ${formatTimestamp(run.assessment_timestamp)}` : "CHENNAI FLOOD MAP"}</span>
          </div>

          {layer === "context" ? (
            <div className="fa2-context-legend">
              <strong>Fusion 1.2 context classes</strong>
              <div><i className="c1" /> Class 1 · U-Net flood, no contextual overlap</div>
              <div><i className="c2" /> Class 2 · U-Net flood overlapping candidate inundation</div>
              <div><i className="c3" /> Class 3 · U-Net flood overlapping JRC permanent water</div>
              <div><i className="c4" /> Class 4 · U-Net flood overlapping both context layers</div>
              <small>Class 0 is U-Net non-flood and is transparent. NoData is transparent.</small>
            </div>
          ) : (
            <div className={`fa2-legend fa2-legend-${selectedLayer.ramp}`}>
              <div className="fa2-legend-copy"><strong>{selectedLayer.short} interpretation</strong><span>{selectedLayer.summary}</span></div>
              <div className="fa2-legend-scale">
                <span>{selectedLayer.legend[0]}</span>
                {layer === "mask" ? <div className="fa2-mask-legend"><i className="fa2-mask-background" /><i className="fa2-mask-flood" /></div> : <div className={`fa2-gradient ${selectedLayer.ramp}`} />}
                <span>{selectedLayer.legend[1]}</span>
              </div>
              <small>Raster values are shown using the selected display scale.</small>
            </div>
          )}
        </div>
      </section>

      <section className="fa2-lower-grid">
        <article className="fa2-info-card">
          <div className="fa2-panel-kicker">SATELLITE INDICATORS</div>
          <h3>Flood assessment</h3>
          <div className="fa2-detail-row"><span>Flood indication pixels</span><strong>{formatNumber(satellite.flooded_pixel_count, 0)}</strong></div>
          <div className="fa2-detail-row"><span>Mapped pixels</span><strong>{formatNumber(satellite.valid_pixel_count, 0)}</strong></div>
          <div className="fa2-detail-row"><span>Flood indication share</span><strong>{satellite.flooded_pixel_fraction == null ? "—" : `${formatNumber(satellite.flooded_pixel_fraction * 100)}%`}</strong></div>
          {context.availability && !String(context.availability).toLowerCase().includes("unavailable") && <div className="fa2-detail-row"><span>Spatial context</span><StatusPill status={context.availability} /></div>}
          {Object.keys(contextClassCounts).length > 0 && (
            <div className="fa2-context-counts">
              <strong>Context class counts</strong>
              {Object.entries(contextClassCounts).map(([classId, count]) => <div key={classId}><span>Class {classId}</span><b>{formatNumber(count, 0)}</b></div>)}
            </div>
          )}
        </article>

        <article className="fa2-info-card">
          <div className="fa2-panel-kicker">RAINFALL OUTLOOK</div>
          <h3>Chennai forecast</h3>
          <div className="fa2-detail-row"><span>Outlook</span><strong>{displayValue(environmental.risk_category, "Available")}</strong></div>
          <div className="fa2-detail-row"><span>Rainfall indicator</span><strong>{environmental.environmental_risk_score == null ? "Available" : `${formatNumber(environmental.environmental_risk_score)} / 100`}</strong></div>
          <div className="fa2-detail-row"><span>Updated</span><strong>{formatTimestamp(weather.retrieved_at)}</strong></div>
        </article>

        <article className="fa2-info-card">
          <div className="fa2-panel-kicker">ASSESSMENT SOURCES</div>
          <h3>Chennai data layers</h3>
          <div className="fa2-provenance-row">
            <span className="fa2-source-symbol sentinel">S1</span>
            <div><strong>Satellite flood analysis</strong><small>Flood probability, classification and confidence</small></div>
            <em>{run?.layers?.probability ? "Ready" : "—"}</em>
          </div>
          <div className="fa2-provenance-row">
            <span className="fa2-source-symbol weather">WX</span>
            <div><strong>Rainfall outlook</strong><small>Forecast context for Greater Chennai</small></div>
            <em>{environmental.risk_category ? "Ready" : "—"}</em>
          </div>
          <div className="fa2-provenance-row">
            <span className="fa2-source-symbol fusion">V2</span>
            <div><strong>Spatial context</strong><small>Flood and water layers for map interpretation</small></div>
            <em>{run?.assessment_available ? "Complete" : "—"}</em>
          </div>
        </article>
      </section>


    </div>
  );
}
