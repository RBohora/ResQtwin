from __future__ import annotations

import os
import re
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
import rasterio

from app.schemas.ai import (
    AIInferenceRequest,
    AIInferenceResponse,
    AIAssessmentRequest,
    AIAssessmentResponse,
)
from app.services.ai_service import AI_INPUT_ROOT, AI_OUTPUT_ROOT, run_ai_inference


router = APIRouter(prefix="/api/v1/ai", tags=["AI / Flood Intelligence"])

SPATIAL_CONTEXT_SCENE_FILENAME = os.environ.get(
    "RESQTWIN_SPATIAL_CONTEXT_SCENE_FILENAME",
    "sentinel1_vv_vh_gcc_2025_utm44n.tif",
)

ALLOWED_ARTIFACTS = {
    "gradcam_tile": ("explainability/gradcam_tile.tif", "image/tiff"),
    "gradcam_diagnostic": ("explainability/gradcam_diagnostic.png", "image/png"),
    "predictive_entropy": ("uncertainty/flood_predictive_entropy.tif", "image/tiff"),
    "confidence_proxy": ("uncertainty/flood_confidence_proxy.tif", "image/tiff"),
    "explanation_json": ("explainability/day7/explanation_summary.json", "application/json"),
    "explanation_markdown": ("explainability/day7/explanation_summary.md", "text/markdown"),
    "probability": ("flood_probability.tif", "image/tiff"),
    "mask": ("flood_mask.tif", "image/tiff"),
}


@router.get("/inputs")
def list_sentinel1_inputs():
    """List selectable preprocessed Sentinel-1 GeoTIFF inputs."""
    if not AI_INPUT_ROOT.exists():
        return {
            "status": "unavailable",
            "count": 0,
            "inputs": [],
            "message": f"Create {AI_INPUT_ROOT} and place a preprocessed two-band Sentinel-1 GeoTIFF inside it.",
        }

    inputs = []
    for path in AI_INPUT_ROOT.iterdir():
        if not path.is_file() or path.suffix.lower() not in {".tif", ".tiff"}:
            continue
        stat = path.stat()
        try:
            with rasterio.open(path) as dataset:
                band_count = dataset.count
                crs = dataset.crs.to_string() if dataset.crs else None
                width, height = dataset.width, dataset.height
                model_compatible = band_count >= 2 and crs is not None
                validation_message = None if model_compatible else (
                    "Expected at least two bands (VV/VH) and a valid CRS."
                )
        except Exception as exc:
            band_count, crs, width, height = None, None, None, None
            model_compatible = False
            validation_message = f"Could not read GeoTIFF: {exc}"

        inputs.append({
            "filename": path.name,
            "size_bytes": stat.st_size,
            "modified_at": datetime.fromtimestamp(
                stat.st_mtime, tz=timezone.utc
            ).isoformat(),
            "band_count": band_count,
            "crs": crs,
            "width": width,
            "height": height,
            "model_compatible": model_compatible,
            "spatial_context_candidate": path.name == SPATIAL_CONTEXT_SCENE_FILENAME,
            "validation_message": validation_message,
        })

    inputs.sort(
        key=lambda item: (item["spatial_context_candidate"], item["modified_at"]),
        reverse=True,
    )
    return {
        "status": "available" if inputs else "unavailable",
        "count": len(inputs),
        "inputs": inputs,
        "message": None if inputs else "No .tif/.tiff inputs found in backend/data/ai_inputs.",
    }


@router.post("/flood-segmentation", response_model=AIInferenceResponse)
def flood_segmentation(request: AIInferenceRequest):
    try:
        return run_ai_inference(request)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/assess-flood-risk", response_model=AIAssessmentResponse)
def assess_flood_risk(request: AIAssessmentRequest):
    """Run U-Net + fresh Open-Meteo retrieval + Fusion 1.2 evidence integration."""
    try:
        # Lazy import keeps the existing Emergency Response APIs available
        # even if a project-level Fusion 1.2 file has not been copied yet.
        from app.services.ai_orchestrator import run_ai_assessment

        return run_ai_assessment(
            input_raster=request.input_raster,
            latitude=request.latitude,
            longitude=request.longitude,
            threshold=request.threshold,
            location_id=request.location_id,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/artifacts/{run_id}/{artifact_name}")
def get_ai_artifact(run_id: str, artifact_name: str):
    """Serve only explicitly allow-listed artifacts belonging to one run."""
    if not re.fullmatch(r"[a-fA-F0-9]{32}", run_id):
        raise HTTPException(status_code=400, detail="Invalid AI run ID.")
    if artifact_name not in ALLOWED_ARTIFACTS:
        raise HTTPException(status_code=404, detail="Artifact not found or not permitted.")

    relative_path, media_type = ALLOWED_ARTIFACTS[artifact_name]
    run_directory = (AI_OUTPUT_ROOT / run_id).resolve()
    artifact_path = (run_directory / relative_path).resolve()

    if not artifact_path.is_relative_to(run_directory):
        raise HTTPException(status_code=403, detail="Access to this artifact is not permitted.")
    if not artifact_path.is_file():
        raise HTTPException(status_code=404, detail="Artifact does not exist for this run.")

    return FileResponse(path=artifact_path, media_type=media_type, filename=artifact_path.name)
