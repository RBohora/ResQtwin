from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import rasterio

from app.schemas.ai import AIInferenceRequest
from app.services.ai_service import run_ai_inference
from app.services.human_layer import build_human_layer


BACKEND_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_ROOT.parent
AI_FLOOD_ROOT = PROJECT_ROOT / "ai" / "flood_prediction" / "src"
if not AI_FLOOD_ROOT.is_dir():
    AI_FLOOD_ROOT = BACKEND_ROOT / "ai" / "flood_prediction" / "src"
if not AI_FLOOD_ROOT.is_dir():
    raise FileNotFoundError(
        "Cannot find ai/flood_prediction/src. Copy the Model 2 source files "
        "(environmental_risk.py, satellite_adapter.py, weather_client.py) "
        "into that folder."
    )
if str(AI_FLOOD_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_FLOOD_ROOT))

from environmental_risk import assess_environmental_risk  # noqa: E402
from satellite_adapter import load_satellite_assessment  # noqa: E402
from weather_client import WeatherAPIError, fetch_weather_inputs  # noqa: E402


# Intekhab's handoff is kept in the project-level ai/v2 folder.
FUSION_V12_CANDIDATES = (
    PROJECT_ROOT / "ai" / "v2" / "fusion_v1_2.py",
    BACKEND_ROOT / "ai" / "v2" / "fusion_v1_2.py",
    PROJECT_ROOT / "ResQTwin_AI_ML_Addon_V1.2" / "fusion_v1_2.py",
)
# The handoff's tests and Sentinel-1 explainability scripts identify this
# specific source scene. Override only after verifying a different context
# mask was generated from that exact scene.
SPATIAL_CONTEXT_SCENE_FILENAME = os.environ.get(
    "RESQTWIN_SPATIAL_CONTEXT_SCENE_FILENAME",
    "sentinel1_vv_vh_gcc_2025_utm44n.tif",
)
SPATIAL_CONTEXT_THRESHOLD = 0.80

SPATIAL_CONTEXT_CANDIDATES = (
    PROJECT_ROOT / "ai" / "v2" / "spatial_context_mask_v2.tif",
    BACKEND_ROOT / "ai" / "v2" / "spatial_context_mask_v2.tif",
    PROJECT_ROOT / "data" / "processed" / "chennai" / "spatial_refinement" / "spatial_context_mask_v2.tif",
)


def _first_existing(paths: tuple[Path, ...]) -> Path | None:
    return next((path for path in paths if path.is_file()), None)


def _load_fusion_v12():
    """Load the handoff by explicit path; do not accidentally import v1.1."""
    fusion_path = _first_existing(FUSION_V12_CANDIDATES)
    if fusion_path is None:
        expected = "\n".join(str(path) for path in FUSION_V12_CANDIDATES)
        raise FileNotFoundError(
            "Fusion 1.2 was not found. Place fusion_v1_2.py in "
            f"<project>/ai/v2/. Checked:\n{expected}"
        )

    spec = importlib.util.spec_from_file_location(
        "resqtwin_fusion_v1_2", fusion_path
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load Fusion 1.2 from {fusion_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module, fusion_path


FUSION_V12, FUSION_V12_PATH = _load_fusion_v12()


def _context_grid_check(
    context_path: Path,
    probability_path: Path,
    mask_path: Path,
) -> tuple[bool, str]:
    """Check exact grid compatibility before handing context to Fusion 1.2."""
    if not context_path.is_file():
        return False, f"Spatial-context raster not found: {context_path}"

    try:
        with rasterio.open(probability_path) as probability_src, \
                rasterio.open(mask_path) as mask_src, \
                rasterio.open(context_path) as context_src:
            reference = (
                probability_src.crs,
                probability_src.width,
                probability_src.height,
                probability_src.transform,
            )
            if mask_src.crs is None or context_src.crs is None:
                return False, "One or more rasters has no CRS."
            if reference[0] is None:
                return False, "Satellite probability raster has no CRS."

            for label, source in (("mask", mask_src), ("spatial context", context_src)):
                actual = (
                    source.crs,
                    source.width,
                    source.height,
                    source.transform,
                )
                if actual != reference:
                    return False, (
                        f"{label.title()} raster does not exactly match the "
                        "current Sentinel-1 inference grid (CRS, dimensions, "
                        "or affine transform differs)."
                    )
    except Exception as exc:
        return False, f"Could not inspect spatial-context raster: {exc}"

    return True, "Spatial-context raster exactly matches the current inference grid."


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    temporary.replace(path)


def discover_xai_artifacts(metadata_path: str) -> dict:
    """Discover per-run explainability and uncertainty files."""
    run_directory = Path(metadata_path).resolve().parent
    expected_artifacts = {
        "gradcam_raster": Path("explainability/gradcam_tile.tif"),
        "gradcam_diagnostic": Path("explainability/gradcam_diagnostic.png"),
        "predictive_entropy": Path("uncertainty/flood_predictive_entropy.tif"),
        "confidence_proxy": Path("uncertainty/flood_confidence_proxy.tif"),
        "day7_summary_json": Path("explainability/day7/explanation_summary.json"),
        "day7_summary_markdown": Path("explainability/day7/explanation_summary.md"),
    }

    artifacts = {}
    for name, relative_path in expected_artifacts.items():
        artifact_path = run_directory / relative_path
        available = artifact_path.is_file()
        artifacts[name] = {
            "available": available,
            "storage_path": str(artifact_path) if available else None,
            "access": "local_backend_storage" if available else "not_generated_or_not_found",
        }

    return {
        "status": "available" if any(item["available"] for item in artifacts.values()) else "unavailable",
        "artifacts": artifacts,
        "note": "XAI paths are backend-local; use the allow-listed AI artifact endpoint for frontend access.",
    }


def build_evidence_pattern(fusion_result: dict[str, Any]) -> dict[str, Any]:
    """Create a transparent source-convergence label, never a combined score.

    The label is a decision-support summary of the existing U-Net thresholded
    detections and Model 2's existing high/very-high weather categories. It is
    not a calibrated flood-risk class or probability.
    """
    satellite = fusion_result.get("satellite_inundation") or {}
    environment = fusion_result.get("environmental_risk") or {}
    context = fusion_result.get("spatial_context") or {}

    flooded_pixels = satellite.get("flooded_pixel_count")
    try:
        satellite_signal = flooded_pixels is not None and int(flooded_pixels) > 0
    except (TypeError, ValueError):
        satellite_signal = False

    weather_category = str(environment.get("risk_category") or "unavailable").lower()
    weather_signal = weather_category in {"high", "very_high"}
    weather_available = environment.get("environmental_risk_score") is not None

    class_counts = context.get("class_counts") or {}
    contextual_overlap_pixels = sum(
        int(class_counts.get(str(class_id), 0) or 0)
        for class_id in (2, 3, 4)
    )
    context_available = context.get("availability") == "available"

    if satellite_signal and weather_signal:
        classification = "two_source_indications"
        headline = "Satellite flood detections coincide with a high environmental weather indicator."
        explanation = (
            "The U-Net marked flood pixels in the selected Sentinel-1 scene, "
            "and the Open-Meteo-derived environmental heuristic returned a "
            "high or very-high category for the Chennai point. These are "
            "converging indicators, not a calibrated combined flood probability."
        )
    elif satellite_signal:
        classification = "satellite_indication"
        headline = "The satellite model detected flood-class pixels; the weather indicator is not high or is unavailable."
        explanation = (
            "The U-Net output contains pixels above its 0.80 classification "
            "threshold. The environmental source does not currently provide "
            "a high or very-high category. This does not invalidate the "
            "satellite detections."
        )
    elif weather_signal:
        classification = "weather_indication_only"
        headline = "The weather heuristic is high or very high, while the U-Net mask has no flood-class pixels above threshold."
        explanation = (
            "The environmental indicator is elevated, but the current "
            "satellite mask did not mark valid pixels as flood at the selected "
            "threshold. A negative mask is not proof that flooding is absent."
        )
    elif not weather_available:
        classification = "satellite_only_weather_unavailable"
        headline = "Only satellite evidence is available for this assessment."
        explanation = (
            "Open-Meteo data was unavailable or insufficient for a valid "
            "environmental score. Missing weather evidence is not zero risk."
        )
    else:
        classification = "no_high_signal_detected"
        headline = "No high source signal was detected in the current inputs."
        explanation = (
            "The current U-Net mask contains no flood-class pixels above "
            "threshold and the environmental heuristic is below its high "
            "categories. This must not be interpreted as proof that flooding "
            "is absent."
        )

    return {
        "classification": classification,
        "headline": headline,
        "explanation": explanation,
        "signals": {
            "satellite_flood_pixels_detected": satellite_signal,
            "flooded_pixel_count": flooded_pixels,
            "environmental_risk_category": weather_category,
            "environmental_score_available": weather_available,
            "spatial_context_available": context_available,
            "contextual_overlap_pixels": contextual_overlap_pixels if context_available else None,
        },
        "method": "transparent source-convergence label; no source-score averaging",
        "calibration_note": (
            "Qualitative decision-support interpretation only. It is not a "
            "calibrated flood-risk class, combined probability, or official warning."
        ),
    }


def run_ai_assessment(
    input_raster: str,
    latitude: float,
    longitude: float,
    threshold: float = 0.80,
    location_id: str = "chennai_gcc",
) -> dict:
    """Run Sentinel-1 U-Net, retrieve Open-Meteo, and fuse evidence with v1.2.

    This is Level 1 evidence fusion: it creates one traceable assessment from
    the current preprocessed Sentinel-1 scene, fresh weather retrieval, and
    compatible categorical spatial context. It does not train a new model,
    acquire Sentinel-1 scenes automatically, or invent a combined probability.
    """

    # 1) Run the trained satellite segmentation model on a selected local scene.
    inference_result = run_ai_inference(
        AIInferenceRequest(
            input_raster=input_raster,
            threshold=threshold,
            demo_mode=False,
        )
    )
    if inference_result.get("status") != "success":
        raise RuntimeError("Satellite inference did not produce a real prediction.")

    # Refresh the experimental spatial forecast in parallel with the point
    # weather assessment and fusion work below. If this source is unavailable,
    # retain the last complete spatial map and report its provenance.
    spatial_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="resqtwin-spatial")
    from app.services.spatial_scenario_service import refresh_live_spatial_scenarios
    spatial_future = spatial_executor.submit(refresh_live_spatial_scenarios)

    metadata_path = inference_result["metadata_path"]
    run_directory = Path(metadata_path).resolve().parent
    satellite_assessment = load_satellite_assessment(metadata_path)

    # 2) Fetch current Open-Meteo inputs for the Chennai study-area location.
    weather_metadata: dict[str, Any]
    try:
        weather_data = fetch_weather_inputs(
            latitude=latitude,
            longitude=longitude,
            location_id=location_id,
            timezone_name="Asia/Kolkata",
        )
        weather_metadata = dict(weather_data["metadata"])
        weather_metadata["availability"] = "available"
        environmental_assessment = assess_environmental_risk(
            observations=weather_data["observations"],
            forecast=weather_data["forecast"],
            prediction_timestamp=weather_metadata["prediction_timestamp"],
            location_id=location_id,
        )
    except WeatherAPIError as exc:
        # A satellite prediction is still useful evidence; never substitute
        # missing weather with zeros or claim the weather source succeeded.
        environmental_assessment = assess_environmental_risk(
            observations=[],
            forecast=[],
            location_id=location_id,
        )
        environmental_assessment["warnings"].append(
            f"Weather source unavailable: {exc}"
        )
        weather_metadata = {
            "provider": "Open-Meteo",
            "availability": "unavailable",
            "error": str(exc),
            "retrieved_at": None,
        }

    # 3) Run Fusion 1.2 without score averaging. First validate the two base
    # streams independently; this also prevents a context failure from
    # discarding a valid satellite + weather assessment.
    fusion_timestamp = datetime.now(timezone.utc).isoformat()
    fusion_result = FUSION_V12.fuse_assessments(
        satellite_assessment=satellite_assessment,
        environmental_assessment=environmental_assessment,
        fusion_timestamp=fusion_timestamp,
    )

    context_path = _first_existing(SPATIAL_CONTEXT_CANDIDATES)
    context_status: dict[str, Any] = {
        "availability": "unavailable",
        "path": str(context_path) if context_path else None,
        "reason": "No spatial_context_mask_v2.tif was found in the expected ai/v2 location.",
    }

    probability_path = Path(satellite_assessment["probability_raster_path"])
    mask_path = Path(satellite_assessment["mask_raster_path"])

    if context_path is not None:
        if Path(input_raster).name != SPATIAL_CONTEXT_SCENE_FILENAME:
            matches = False
            reason = (
                "Fusion 1.2 context handoff is tied to input scene "
                f"'{SPATIAL_CONTEXT_SCENE_FILENAME}', not '{Path(input_raster).name}'."
            )
        elif abs(float(threshold) - SPATIAL_CONTEXT_THRESHOLD) > 1e-9:
            matches = False
            reason = (
                f"Fusion 1.2 context handoff was generated with threshold "
                f"{SPATIAL_CONTEXT_THRESHOLD:.2f}; this run used {float(threshold):.2f}."
            )
        else:
            matches, reason = _context_grid_check(
                context_path,
                probability_path,
                mask_path,
            )
        if matches:
            try:
                fusion_result = FUSION_V12.fuse_assessments(
                    satellite_assessment=satellite_assessment,
                    environmental_assessment=environmental_assessment,
                    fusion_timestamp=fusion_timestamp,
                    spatial_context_assessment={
                        "categorical_mask_raster_path": str(context_path)
                    },
                )
                # Copy the validated source into this immutable run folder so
                # this run's map layer cannot later drift with a replaced file.
                run_context_path = run_directory / "spatial_context_mask_v2.tif"
                shutil.copy2(context_path, run_context_path)
                context_status = {
                    "availability": "available",
                    "path": str(run_context_path.resolve()),
                    "source_path": str(context_path.resolve()),
                    "reason": reason,
                }
            except Exception as exc:
                context_status = {
                    "availability": "unavailable",
                    "path": str(context_path),
                    "reason": f"Fusion 1.2 rejected the context raster: {exc}",
                }
        else:
            context_status["reason"] = reason

    if context_status["availability"] != "available":
        fusion_result["spatial_context"] = {
            "availability": "unavailable",
            "interpretation": (
                "Spatial-context evidence was not applied to this run. "
                "The satellite and environmental streams remain available separately."
            ),
            "reason": context_status["reason"],
        }
        fusion_result.setdefault("warnings", []).append(
            "Spatial context was not integrated for this run: " + context_status["reason"]
        )
        fusion_result.setdefault("data_quality", {})["spatial_context_available"] = False
    else:
        fusion_result.setdefault("data_quality", {})["spatial_context_available"] = True

    # 4) Build the cautious human-readable decision-support layer.
    human_layer = build_human_layer(
        satellite_assessment=satellite_assessment,
        environmental_assessment=environmental_assessment,
        fusion=fusion_result,
    )

    # 5) Create a readable cross-source evidence pattern without inventing
    # a combined probability or calibrated scalar risk score.
    decision_support = build_evidence_pattern(fusion_result)

    try:
        spatial_prediction = spatial_future.result(timeout=330)
    except Exception as exc:
        spatial_prediction = {
            "status": "refresh_unavailable",
            "error": f"{type(exc).__name__}: {exc}",
            "fallback": "The last complete spatial scenario remains available.",
        }
    finally:
        spatial_executor.shutdown(wait=False, cancel_futures=True)

    # 6) Discover existing XAI outputs (these are not regenerated here).
    explainability = discover_xai_artifacts(metadata_path)

    inference_metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    provenance = {
        "assessment_version": "resqtwin-level1-fusion-v1.2",
        "fusion_module_version": fusion_result.get("fusion_version"),
        "fusion_module_path": str(FUSION_V12_PATH.resolve()),
        "location_id": location_id,
        "latitude": latitude,
        "longitude": longitude,
        "input_raster_filename": input_raster,
        "input_scene_path": inference_metadata.get("input_scene"),
        "checkpoint": inference_metadata.get("checkpoint"),
        "checkpoint_metadata": inference_metadata.get("checkpoint_metadata", {}),
        "model_version": inference_metadata.get("model_version"),
        "inference_timestamp": satellite_assessment["inference_timestamp"],
        "acquisition_timestamp": satellite_assessment.get("acquisition_timestamp"),
        "acquisition_timestamp_status": inference_metadata.get("acquisition_timestamp_status"),
        "weather_provider": weather_metadata.get("provider"),
        "weather_availability": weather_metadata.get("availability"),
        "weather_retrieved_at": weather_metadata.get("retrieved_at"),
        "spatial_context": context_status,
        "spatial_context_expected_scene": SPATIAL_CONTEXT_SCENE_FILENAME,
        "spatial_context_threshold": SPATIAL_CONTEXT_THRESHOLD,
    }

    limitations = [
        "Sentinel-1 inference uses the selected preprocessed GeoTIFF already stored in backend/data/ai_inputs; this workflow does not download new Sentinel-1 scenes.",
        "Open-Meteo is retrieved when an assessment is run. Its past precipitation values are weather-model-derived estimates, not verified rain-gauge observations.",
        "The environmental risk score is an experimental rule-based heuristic, not a calibrated flood probability.",
        "Spatial context is included only when its CRS, dimensions, and affine transform exactly match this inference run.",
        "Candidate inundation and JRC permanent-water overlaps are contextual evidence, not independent ground truth.",
        "Fusion preserves the satellite and environmental streams separately; it does not generate a combined flood probability or calibrated overall risk score.",
        "The U-Net pixel fraction describes valid pixels in the processed raster, not the percentage of Chennai flooded.",
        "Acquisition time remains unverified when it is absent from the Sentinel-1 source metadata.",
        "Entropy and confidence proxy are model-score-derived indicators, not calibrated probabilities of model error.",
        "This application is decision support, not an official flood warning or evacuation authority.",
    ]

    assessment = {
        "status": "success",
        "assessment_version": "resqtwin-level1-fusion-v1.2",
        "assessment_timestamp": fusion_timestamp,
        "satellite_inference": inference_result,
        "satellite_assessment": satellite_assessment,
        "environmental_assessment": environmental_assessment,
        "weather_source_metadata": weather_metadata,
        "fusion": fusion_result,
        "human_layer": human_layer,
        "decision_support": decision_support,
        "spatial_prediction": spatial_prediction,
        "explainability": explainability,
        "provenance": provenance,
        "limitations": limitations,
    }

    # Persist the assessment beside its rasters. The latest endpoint reads this
    # exact file, so the UI can distinguish an integrated run from an old raster.
    _write_json_atomic(run_directory / "fusion_assessment.json", fusion_result)
    _write_json_atomic(run_directory / "assessment.json", assessment)

    return assessment
