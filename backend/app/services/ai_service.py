from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

from app.schemas.ai import AIInferenceRequest


BACKEND_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_ROOT.parent

AI_INPUT_ROOT = (BACKEND_ROOT / "data" / "ai_inputs").resolve()
AI_OUTPUT_ROOT = BACKEND_ROOT / "data" / "ai_outputs"

# Prefer a dedicated AI interpreter, but use the active backend interpreter
# when ai_venv is not present. Set RESQTWIN_AI_PYTHON to override explicitly.
_AI_PYTHON_CANDIDATES = [
    Path(os.environ["RESQTWIN_AI_PYTHON"]) if os.environ.get("RESQTWIN_AI_PYTHON") else None,
    BACKEND_ROOT / "ai_venv" / "Scripts" / "python.exe",
    Path(sys.executable),
]
AI_PYTHON = next(
    (candidate for candidate in _AI_PYTHON_CANDIDATES if candidate and candidate.is_file()),
    Path(sys.executable),
)

INFERENCE_SCRIPT = Path(
    os.environ.get(
        "RESQTWIN_INFERENCE_SCRIPT",
        str(PROJECT_ROOT / "ai" / "satellite" / "src" / "infer_sentinel1_scene.py"),
    )
).resolve()

CHECKPOINT = Path(
    os.environ.get(
        "RESQTWIN_UNET_CHECKPOINT",
        str(PROJECT_ROOT / "ai" / "satellite" / "checkpoints" / "positive_weight_5" / "best.pt"),
    )
).resolve()

UNCERTAINTY_SCRIPT = Path(
    os.environ.get(
        "RESQTWIN_UNCERTAINTY_SCRIPT",
        str(PROJECT_ROOT / "ai" / "satellite" / "src" / "generate_flood_uncertainty.py"),
    )
).resolve()


def _resolve_input_path(filename: str) -> Path:
    """Only permit a direct child of backend/data/ai_inputs."""
    if not filename or Path(filename).name != filename:
        raise ValueError("Select a GeoTIFF filename from the available Sentinel-1 inputs.")

    root = AI_INPUT_ROOT
    candidate = (root / filename).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError("Input raster must be inside backend/data/ai_inputs.") from exc

    if candidate.suffix.lower() not in {".tif", ".tiff"}:
        raise ValueError("Input raster must be a .tif or .tiff file.")
    if not candidate.is_file():
        raise FileNotFoundError(f"Input raster not found: {candidate}")

    return candidate


def _run_process(command: list[str], *, timeout: int, environment: dict[str, str], label: str):
    try:
        completed = subprocess.run(
            command,
            cwd=str(PROJECT_ROOT),
            env=environment,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"{label} exceeded its {timeout}-second timeout.") from exc

    if completed.returncode != 0:
        error_output = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(
            f"{label} failed (exit code {completed.returncode}). "
            f"Details: {error_output[-4000:]}"
        )
    return completed


def run_ai_inference(request: AIInferenceRequest) -> dict:
    """Run the trained Sentinel-1 U-Net, uncertainty generation and graph update."""
    input_path = _resolve_input_path(request.input_raster)

    if not 0 < request.threshold < 1:
        raise ValueError("Threshold must be between 0 and 1.")
    if not INFERENCE_SCRIPT.is_file():
        raise FileNotFoundError(f"Satellite inference script not found: {INFERENCE_SCRIPT}")
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f"Trained U-Net checkpoint not found: {CHECKPOINT}")
    if not AI_PYTHON.is_file():
        raise FileNotFoundError(f"AI Python interpreter not found: {AI_PYTHON}")

    if request.demo_mode:
        return {
            "status": "demo_success",
            "message": "Demo request accepted. No trained model was executed and no real flood prediction was generated.",
            "threshold": request.threshold,
        }

    AI_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    run_id = uuid.uuid4().hex
    output_dir = AI_OUTPUT_ROOT / run_id
    output_dir.mkdir(parents=True, exist_ok=False)

    environment = os.environ.copy()
    existing_pythonpath = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = (
        str(PROJECT_ROOT)
        if not existing_pythonpath
        else str(PROJECT_ROOT) + os.pathsep + existing_pythonpath
    )

    command = [
        str(AI_PYTHON),
        str(INFERENCE_SCRIPT),
        "--input", str(input_path),
        "--output-dir", str(output_dir),
        "--checkpoint", str(CHECKPOINT),
        "--threshold", str(request.threshold),
    ]
    completed = _run_process(
        command,
        timeout=3600,
        environment=environment,
        label="Sentinel-1 U-Net inference",
    )

    metadata_path = output_dir / "inference_metadata.json"
    probability_path = output_dir / "flood_probability.tif"
    mask_path = output_dir / "flood_mask.tif"
    for required_file in (metadata_path, probability_path, mask_path):
        if not required_file.is_file():
            raise RuntimeError(f"Inference completed without expected output: {required_file.name}")

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError("Could not read inference_metadata.json.") from exc

    # Enrich the run record with the exact input selected by the operator.
    metadata["run_id"] = run_id
    metadata["input_raster_filename"] = input_path.name
    metadata["input_raster_size_bytes"] = input_path.stat().st_size
    metadata["checkpoint"] = str(CHECKPOINT)
    metadata["inference_interpreter"] = str(AI_PYTHON)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    inference_timestamp = metadata.get("inference_completed_at")
    scene = metadata.get("scene_metadata", {})

    # Keep the existing Shivanshu AI flood-graph update. A graph failure must
    # not discard a successful U-Net prediction.
    try:
        from app.services.flood_graph_update_service import update_ai_flood_graph

        graph_update = update_ai_flood_graph(
            mask_path=mask_path,
            probability_path=probability_path,
            run_id=run_id,
            inference_timestamp=inference_timestamp,
        )
    except Exception as exc:
        graph_update = {
            "status": "failed",
            "run_id": run_id,
            "error": str(exc),
            "note": "AI inference succeeded, but the previous in-memory routing graph was retained.",
        }

    # Generate entropy/confidence artifacts per run. These are diagnostics of
    # model scores, not calibrated uncertainty intervals.
    uncertainty_dir = output_dir / "uncertainty"
    uncertainty_status = {"status": "pending", "output_dir": str(uncertainty_dir.resolve())}
    try:
        if not UNCERTAINTY_SCRIPT.is_file():
            raise FileNotFoundError(f"Uncertainty script not found: {UNCERTAINTY_SCRIPT}")
        uncertainty_dir.mkdir(parents=True, exist_ok=True)
        uncertainty_command = [
            str(AI_PYTHON),
            str(UNCERTAINTY_SCRIPT),
            "--probability", str(probability_path),
            "--output-dir", str(uncertainty_dir),
        ]
        uncertainty_completed = _run_process(
            uncertainty_command,
            timeout=600,
            environment=environment,
            label="Flood uncertainty generation",
        )
        entropy_path = uncertainty_dir / "flood_predictive_entropy.tif"
        confidence_path = uncertainty_dir / "flood_confidence_proxy.tif"
        uncertainty_metadata_path = uncertainty_dir / "uncertainty_metadata.json"
        for file_path in (entropy_path, confidence_path, uncertainty_metadata_path):
            if not file_path.is_file():
                raise RuntimeError(f"Expected uncertainty output missing: {file_path.name}")
        uncertainty_status.update({
            "status": "success",
            "entropy_raster": str(entropy_path.resolve()),
            "confidence_raster": str(confidence_path.resolve()),
            "metadata_path": str(uncertainty_metadata_path.resolve()),
            "process_output": uncertainty_completed.stdout[-2000:],
        })
    except Exception as exc:
        uncertainty_status.update({"status": "failed", "error": str(exc)})

    graph_update_status = graph_update.get("status")
    if graph_update_status == "success":
        graph_message = (
            f" Flood graph updated: {graph_update.get('directed_edges_updated')} "
            f"directed edges; status counts={graph_update.get('status_counts', {})}."
        )
    else:
        graph_message = (
            " Flood graph update failed; previous graph retained. "
            f"Reason: {graph_update.get('error', 'unknown error')}."
        )

    return {
        "status": "success",
        "run_id": run_id,
        "input_raster_filename": input_path.name,
        "probability_raster": str(probability_path.resolve()),
        "mask_raster": str(mask_path.resolve()),
        "metadata_path": str(metadata_path.resolve()),
        "threshold": metadata.get("threshold", request.threshold),
        "crs": scene.get("crs"),
        "width": scene.get("width"),
        "height": scene.get("height"),
        "model_version": metadata.get("model_version"),
        "inference_timestamp": inference_timestamp,
        "acquisition_timestamp": metadata.get("acquisition_timestamp"),
        "acquisition_timestamp_status": metadata.get("acquisition_timestamp_status"),
        "graph_update": graph_update,
        "uncertainty": uncertainty_status,
        "message": "Trained Sentinel-1 U-Net inference completed successfully." + graph_message,
        "process_output": completed.stdout[-4000:],
    }
