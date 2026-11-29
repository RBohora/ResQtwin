from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.warp import transform_bounds

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response

from app.services.flood_hotspot_service import build_flood_hotspot_geojson
from app.services.spatial_scenario_service import (
    HORIZONS,
    horizon_directory,
    latest_scenario_manifest,
    scenario_raster_path,
    validate_horizon,
)


router = APIRouter(prefix="/api/v1/flood-intelligence", tags=["Flood Intelligence"])

BACKEND_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = BACKEND_ROOT / "data" / "ai_outputs"

LAYERS = {
    "probability": "flood_probability.tif",
    "mask": "flood_mask.tif",
    "entropy": "uncertainty/flood_predictive_entropy.tif",
    "confidence": "uncertainty/flood_confidence_proxy.tif",
    "context": "spatial_context_mask_v2.tif",
}


def find_latest_run() -> Path:
    """Find the latest completed U-Net run, preferring fully fused assessments."""
    if not OUTPUT_ROOT.exists():
        raise HTTPException(status_code=404, detail="AI output directory not found")

    candidates: list[tuple[float, Path]] = []
    for folder in OUTPUT_ROOT.iterdir():
        if not folder.is_dir():
            continue
        metadata = folder / "inference_metadata.json"
        probability = folder / "flood_probability.tif"
        mask = folder / "flood_mask.tif"
        if not (metadata.is_file() and probability.is_file() and mask.is_file()):
            continue

        assessment = folder / "assessment.json"
        sort_timestamp = assessment.stat().st_mtime if assessment.is_file() else metadata.stat().st_mtime
        candidates.append((sort_timestamp, folder))

    if not candidates:
        raise HTTPException(status_code=404, detail="No completed inference run found")
    return max(candidates, key=lambda item: item[0])[1]


def read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def resolve_run(run_id: str) -> Path:
    if len(run_id) != 32 or any(char not in "0123456789abcdef" for char in run_id.lower()):
        raise HTTPException(status_code=400, detail="Invalid run ID")

    root = OUTPUT_ROOT.resolve()
    folder = (root / run_id).resolve()
    if not folder.is_relative_to(root) or not folder.is_dir():
        raise HTTPException(status_code=404, detail="Run not found")
    return folder


@router.get("/latest")
def latest_run():
    folder = find_latest_run()
    metadata = read_json(folder / "inference_metadata.json")
    uncertainty = read_json(folder / "uncertainty" / "uncertainty_metadata.json")
    assessment = read_json(folder / "assessment.json")
    if not assessment:
        # Backward-compatible support for a run that only has a fusion file.
        fusion_only = read_json(folder / "fusion_assessment.json")
        if fusion_only:
            assessment = {"fusion": fusion_only, "status": "partial"}

    scene = metadata.get("scene_metadata", {})
    availability = {
        name: (folder / relative).is_file()
        for name, relative in LAYERS.items()
    }
    fusion = assessment.get("fusion") or {}
    environmental = assessment.get("environmental_assessment") or {}
    weather_metadata = assessment.get("weather_source_metadata") or {}
    provenance = assessment.get("provenance") or {}

    return {
        "status": "available",
        "run_id": folder.name,
        "assessment_available": bool(assessment.get("status") == "success"),
        "assessment_status": assessment.get("status", "saved_inference_only"),
        "assessment_version": assessment.get("assessment_version"),
        "assessment_timestamp": assessment.get("assessment_timestamp"),
        "input_raster_filename": metadata.get("input_raster_filename") or metadata.get("input_scene_filename"),
        "threshold": metadata.get("threshold", 0.8),
        "model_version": metadata.get("model_version"),
        "checkpoint_metadata": metadata.get("checkpoint_metadata", {}),
        "inference_timestamp": metadata.get("inference_completed_at"),
        "acquisition_timestamp": metadata.get("acquisition_timestamp"),
        "acquisition_timestamp_status": metadata.get("acquisition_timestamp_status"),
        "crs": scene.get("crs"),
        "width": scene.get("width"),
        "height": scene.get("height"),
        "layers": availability,
        "uncertainty_metadata": uncertainty,
        "fusion": fusion,
        "environmental_assessment": environmental,
        "weather_source_metadata": weather_metadata,
        "human_layer": assessment.get("human_layer"),
        "decision_support": assessment.get("decision_support"),
        "spatial_prediction": assessment.get("spatial_prediction"),
        "explainability": assessment.get("explainability"),
        "provenance": provenance,
        "limitations": assessment.get("limitations", []),
        "notes": [
            "The Sentinel-1 raster is a model prediction, not a verified live flood observation.",
            "Open-Meteo precipitation values are weather-model-derived estimates, not rain-gauge observations.",
            "The environmental score is experimental and is not a calibrated flood probability.",
            "Spatial context is included only when its grid exactly matches this inference run.",
            "No combined flood probability or calibrated overall risk score is produced.",
            "Unavailable layers or inputs must not be interpreted as zero flood risk.",
        ],
    }


@router.get("/spatial-scenarios/latest")
def latest_spatial_scenarios():
    """Describe the latest 1h/3h/6h experimental rainfall scenarios."""
    try:
        return latest_scenario_manifest()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=422, detail=f"Spatial scenario metadata is invalid: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not load spatial scenarios: {exc}") from exc


@router.get("/spatial-scenarios/{horizon}/{layer}.png")
def spatial_scenario_raster_png(horizon: str, layer: str):
    """Render one georeferenced experimental scenario raster as a map overlay."""
    if horizon not in HORIZONS:
        raise HTTPException(status_code=404, detail="Unknown scenario horizon.")
    try:
        path = scenario_raster_path(horizon, layer)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    try:
        with rasterio.open(path) as src:
            values = src.read(1, masked=True).astype("float32").filled(np.nan)
            valid = np.isfinite(values)
            rgba = np.zeros((*values.shape, 4), dtype=np.uint8)

            if layer == "risk_category":
                # 0/unavailable and NoData remain transparent. These colors
                # describe the rainfall index categories, not flood probability.
                palette = {
                    1: (56, 160, 155, 88),
                    2: (241, 194, 84, 135),
                    3: (235, 132, 65, 175),
                    4: (225, 74, 70, 205),
                }
                for code, color in palette.items():
                    rgba[valid & (values == code)] = color
            elif layer == "risk_score":
                score = np.clip(values, 0, 100)
                ratio = score / 100.0
                rgba[..., 0] = 240
                rgba[..., 1] = (188 * (1.0 - ratio)).astype(np.uint8)
                rgba[..., 2] = 62
                rgba[..., 3] = np.where(valid & (score > 0), 45 + 170 * ratio, 0).astype(np.uint8)
            elif layer == "uncertainty":
                uncertainty = np.clip(values, 0, 100) / 100.0
                rgba[..., 0] = 153
                rgba[..., 1] = 99
                rgba[..., 2] = 222
                rgba[..., 3] = np.where(valid, 45 + 145 * uncertainty, 0).astype(np.uint8)
            elif layer == "data_quality":
                good = valid & (values == 1)
                rgba[good] = (57, 185, 142, 82)
            else:
                raise HTTPException(status_code=404, detail="Unknown scenario layer.")

            west, south, east, north = transform_bounds(
                src.crs, "EPSG:4326", *src.bounds, densify_pts=21
            )
            image = Image.fromarray(rgba, mode="RGBA")
            image.thumbnail((1800, 1800), Image.Resampling.LANCZOS)

        buffer = io.BytesIO()
        image.save(buffer, format="PNG", optimize=True)
        return Response(
            buffer.getvalue(),
            media_type="image/png",
            headers={
                "X-Raster-West": str(west),
                "X-Raster-South": str(south),
                "X-Raster-East": str(east),
                "X-Raster-North": str(north),
                "X-Scenario-Horizon": horizon,
                "Access-Control-Expose-Headers": "X-Raster-West, X-Raster-South, X-Raster-East, X-Raster-North, X-Scenario-Horizon",
                "Cache-Control": "no-store",
            },
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not render {horizon} {layer} raster: {exc}") from exc


@router.get("/spatial-scenarios/{horizon}/risk-category.geojson")
def spatial_scenario_category_geojson(horizon: str):
    """Return the category polygons and source metadata for one horizon."""
    try:
        horizon = validate_horizon(horizon)
        path = horizon_directory(horizon) / f"gcc_flood_risk_{horizon}_risk_category.geojson"
        if not path.is_file():
            raise FileNotFoundError(f"Risk-category GeoJSON is unavailable for {horizon}.")
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=422, detail=f"Risk-category GeoJSON is invalid: {exc}") from exc
    fusion = assessment.get("fusion") or {}
    environmental = assessment.get("environmental_assessment") or {}
    weather_metadata = assessment.get("weather_source_metadata") or {}
    provenance = assessment.get("provenance") or {}

    return {
        "status": "available",
        "run_id": folder.name,
        "assessment_available": bool(assessment.get("status") == "success"),
        "assessment_status": assessment.get("status", "saved_inference_only"),
        "assessment_version": assessment.get("assessment_version"),
        "assessment_timestamp": assessment.get("assessment_timestamp"),
        "input_raster_filename": metadata.get("input_raster_filename") or metadata.get("input_scene_filename"),
        "threshold": metadata.get("threshold", 0.8),
        "model_version": metadata.get("model_version"),
        "checkpoint_metadata": metadata.get("checkpoint_metadata", {}),
        "inference_timestamp": metadata.get("inference_completed_at"),
        "acquisition_timestamp": metadata.get("acquisition_timestamp"),
        "acquisition_timestamp_status": metadata.get("acquisition_timestamp_status"),
        "crs": scene.get("crs"),
        "width": scene.get("width"),
        "height": scene.get("height"),
        "layers": availability,
        "uncertainty_metadata": uncertainty,
        "fusion": fusion,
        "environmental_assessment": environmental,
        "weather_source_metadata": weather_metadata,
        "human_layer": assessment.get("human_layer"),
        "decision_support": assessment.get("decision_support"),
        "explainability": assessment.get("explainability"),
        "provenance": provenance,
        "limitations": assessment.get("limitations", []),
        "notes": [
            "The Sentinel-1 raster is a model prediction, not a verified live flood observation.",
            "Open-Meteo is retrieved when an assessment is run; precipitation history is weather-model-derived, not a rain-gauge record.",
            "The environmental score is experimental and is not a calibrated flood probability.",
            "Spatial context is included only when its grid exactly matches this inference run.",
            "No combined flood probability or calibrated overall risk score is produced.",
            "Unavailable layers or inputs must not be interpreted as zero flood risk.",
        ],
    }


@router.get("/raster/{run_id}/{layer}.png")
def raster_png(run_id: str, layer: str):
    folder = resolve_run(run_id)
    if layer not in LAYERS:
        raise HTTPException(status_code=404, detail="Unknown raster layer")

    path = (folder / LAYERS[layer]).resolve()
    if not path.is_relative_to(folder.resolve()) or not path.is_file():
        raise HTTPException(status_code=404, detail="Raster layer unavailable")

    try:
        with rasterio.open(path) as src:
            values = src.read(1, masked=True).astype("float32").filled(np.nan)
            valid = np.isfinite(values)
            if not valid.any():
                raise ValueError("Raster has no valid pixels")

            rgba = np.zeros((*values.shape, 4), dtype=np.uint8)

            if layer == "probability":
                v = np.clip(values, 0, 1)
                rgba[..., 0] = 245
                rgba[..., 1] = 75
                rgba[..., 2] = 45
                rgba[..., 3] = np.where(valid & (v >= 0.02), (35 + 190 * v).astype(np.uint8), 0)

            elif layer == "mask":
                flooded = valid & (values > 0.5)
                rgba[flooded] = [235, 65, 55, 190]

            elif layer == "entropy":
                low, high = np.nanpercentile(values[valid], [2, 98])
                v = np.clip((values - low) / max(high - low, 1e-8), 0, 1)
                rgba[..., 0] = 50
                rgba[..., 1] = 100
                rgba[..., 2] = 230
                rgba[..., 3] = np.where(valid, (35 + 170 * v).astype(np.uint8), 0)

            elif layer == "confidence":
                v = np.clip(values, 0, 1)
                rgba[..., 0] = 35
                rgba[..., 1] = 190
                rgba[..., 2] = 120
                rgba[..., 3] = np.where(valid, (35 + 180 * v).astype(np.uint8), 0)

            elif layer == "context":
                # Class 0 is non-flood background and remains transparent.
                # Other colors denote contextual overlaps, not flood severity.
                context_palette = {
                    1: (232, 171, 75, 185),   # U-Net flood, no context overlap
                    2: (232, 105, 65, 195),   # overlap candidate inundation
                    3: (65, 165, 205, 195),   # overlap JRC permanent water
                    4: (157, 112, 205, 205),  # overlap both context sources
                }
                for class_value, color in context_palette.items():
                    rgba[valid & (values == class_value)] = color

            rgba[~valid, 3] = 0
            image = Image.fromarray(rgba, mode="RGBA")
            image.thumbnail((1800, 1800), Image.Resampling.LANCZOS)
            west, south, east, north = transform_bounds(
                src.crs, "EPSG:4326", *src.bounds, densify_pts=21
            )

        buffer = io.BytesIO()
        image.save(buffer, format="PNG", optimize=True)
        return Response(
            buffer.getvalue(),
            media_type="image/png",
            headers={
                "X-Raster-West": str(west),
                "X-Raster-South": str(south),
                "X-Raster-East": str(east),
                "X-Raster-North": str(north),
                "Access-Control-Expose-Headers": "X-Raster-West, X-Raster-South, X-Raster-East, X-Raster-North",
                "Cache-Control": "no-store",
            },
        )
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not render raster: {exc}") from exc


@router.get("/hotspots/{run_id}.geojson")
def run_hotspots(
    run_id: str,
    merge_gap_m: float = Query(default=40.0, ge=0.0, le=200.0),
    limit: int = Query(default=250, ge=1, le=500),
):
    """Return grouped U-Net indication zones for one saved inference run."""
    folder = resolve_run(run_id)
    try:
        return build_flood_hotspot_geojson(
            folder,
            run_id,
            merge_gap_m=merge_gap_m,
            limit=limit,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not build flood hotspots: {exc}") from exc
