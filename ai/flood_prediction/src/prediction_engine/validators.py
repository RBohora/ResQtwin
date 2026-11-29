"""Validation utilities for prediction-engine inputs."""

from datetime import datetime, timedelta, timezone
from math import isclose

from .grid import GCC_REFERENCE_GRID

from .contracts import (
    EnvironmentalEvidence,
    PredictionRequest,
    RainfallEvidence,
    RasterMetadata,
    SatelliteEvidence,
)


SUPPORTED_RAINFALL_UNITS = {"mm", "mm/hr"}
SUPPORTED_TEMPORAL_SEMANTICS = {
    "instantaneous_rate",
    "interval_accumulation",
}


def _require_aware_datetime(value, field_name):
    if value is None:
        raise ValueError(f"{field_name} is required.")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware.")


def validate_raster_compatibility(
    reference: RasterMetadata,
    candidate: RasterMetadata,
    tolerance: float = 1e-8,
) -> None:
    """Require matching CRS, dimensions and affine transforms."""

    if reference.crs != candidate.crs:
        raise ValueError("Raster CRS mismatch.")

    if (reference.width, reference.height) != (
        candidate.width,
        candidate.height,
    ):
        raise ValueError("Raster dimensions mismatch.")

    if len(reference.transform) != len(candidate.transform):
        raise ValueError("Raster transform length mismatch.")

    if not all(
        isclose(a, b, rel_tol=tolerance, abs_tol=tolerance)
        for a, b in zip(reference.transform, candidate.transform)
    ):
        raise ValueError("Raster affine transforms are incompatible.")


def validate_satellite_evidence(
    evidence: SatelliteEvidence,
    issue_time: datetime,
) -> None:
    """Validate satellite evidence temporal and metadata eligibility."""

    _require_aware_datetime(issue_time, "issue_time")
    _require_aware_datetime(
        evidence.acquisition_time,
        "satellite acquisition_time",
    )

    if evidence.acquisition_time > issue_time:
        raise ValueError(
            "Satellite acquisition occurs after forecast issue time."
        )

    if not evidence.probability_path or not evidence.mask_path:
        raise ValueError("Satellite probability and mask paths are required.")

    if not evidence.source_id:
        raise ValueError("Satellite source_id is required.")


def validate_rainfall_evidence(
    evidence: RainfallEvidence,
    issue_time: datetime,
) -> None:
    """Validate rainfall units, temporal semantics and interval coverage."""

    _require_aware_datetime(issue_time, "issue_time")
    _require_aware_datetime(evidence.issue_time, "rainfall issue_time")
    _require_aware_datetime(evidence.valid_time, "rainfall valid_time")

    if not evidence.source_id:
        raise ValueError("Rainfall source_id is required.")
    if not evidence.raster_path:
        raise ValueError("Rainfall raster_path is required.")

    valid_unit_semantics = {
        ("mm/hr", "instantaneous_rate"),
        ("mm", "interval_accumulation"),
    }
    if (evidence.units, evidence.temporal_semantics) not in valid_unit_semantics:
        raise ValueError("Rainfall units and temporal semantics are incompatible.")

    if evidence.is_forecast and evidence.issue_time > issue_time:
        raise ValueError("Rainfall forecast was issued after prediction issue time.")

    if evidence.valid_time < evidence.issue_time:
        raise ValueError("Rainfall valid_time precedes its issue_time.")

    if evidence.temporal_semantics == "instantaneous_rate":
        if evidence.valid_start_time is not None:
            raise ValueError(
                "Instantaneous rainfall rate must not declare an interval start."
            )
    else:
        _require_aware_datetime(
            evidence.valid_start_time,
            "rainfall valid_start_time",
        )
        if evidence.valid_start_time >= evidence.valid_time:
            raise ValueError(
                "Accumulation interval start must precede its valid_time."
            )

    if not evidence.is_forecast:
        if evidence.valid_time > issue_time:
            raise ValueError(
                "Historical rainfall evidence extends beyond prediction issue time."
            )
        if (
            evidence.valid_start_time is not None
            and evidence.valid_start_time > issue_time
        ):
            raise ValueError(
                "Historical rainfall interval starts after prediction issue time."
            )

def validate_environmental_evidence(
    evidence: EnvironmentalEvidence,
    issue_time: datetime,
    max_age: timedelta = timedelta(hours=3),
) -> None:
    """Validate Model 2 supporting evidence freshness and score."""

    if not evidence.available:
        raise ValueError("Environmental assessment is unavailable.")

    _require_aware_datetime(issue_time, "issue_time")
    _require_aware_datetime(
        evidence.assessment_time,
        "environmental assessment_time",
    )

    if evidence.assessment_time > issue_time:
        raise ValueError(
            "Environmental assessment occurs after prediction issue time."
        )

    age = issue_time - evidence.assessment_time

    if age > max_age:
        raise ValueError("Environmental assessment is stale.")

    if evidence.score is not None and not 0 <= evidence.score <= 100:
        raise ValueError("Environmental score must be between 0 and 100.")


def validate_prediction_request(request: PredictionRequest) -> list[str]:
    """Validate all supplied evidence and return accepted input names.

    Missing optional inputs are not silently treated as zero.
    Availability decisions are handled separately.
    """

    _require_aware_datetime(request.issue_time, "request issue_time")

    accepted = []

    if request.satellite is not None:
        validate_satellite_evidence(
            request.satellite,
            request.issue_time,
        )
        validate_raster_compatibility(
            GCC_REFERENCE_GRID,
            request.satellite.metadata,
        )

        inspect_raster_file(
            request.satellite.probability_path,
            GCC_REFERENCE_GRID,
            value_range=(0.0, 1.0),
        )

        inspect_raster_file(
            request.satellite.mask_path,
            GCC_REFERENCE_GRID,
            allowed_values={0, 1},
        )

        accepted.append("satellite")

    if request.rainfall is not None:
        validate_rainfall_evidence(
            request.rainfall,
            request.issue_time,
        )
        validate_raster_compatibility(
            GCC_REFERENCE_GRID,
            request.rainfall.metadata,
        )

        inspect_raster_file(
            request.rainfall.raster_path,
            GCC_REFERENCE_GRID,
            value_range=(0.0, float("inf")),
        )

        accepted.append("rainfall")

    if request.environmental is not None:
        validate_environmental_evidence(
            request.environmental,
            request.issue_time,
        )
        accepted.append("environmental")

    return accepted

def inspect_raster_file(
    raster_path: str,
    expected: RasterMetadata,
    band: int = 1,
    value_range: tuple[float, float] | None = None,
    allowed_values: set | None = None,
) -> dict:
    """Inspect an actual raster file and validate its spatial integrity."""

    from pathlib import Path

    import numpy as np
    import rasterio

    path = Path(raster_path)

    if not path.is_file():
        raise FileNotFoundError(f"Raster file does not exist: {path}")

    try:
        with rasterio.open(path) as dataset:
            if band < 1 or band > dataset.count:
                raise ValueError(f"Requested band {band} is unavailable.")

            actual_crs = dataset.crs.to_string() if dataset.crs else ""

            actual_metadata = RasterMetadata(
                crs=actual_crs,
                width=dataset.width,
                height=dataset.height,
                transform=tuple(dataset.transform)[:6],
                resolution_x=abs(dataset.transform.a),
                resolution_y=abs(dataset.transform.e),
                nodata=dataset.nodata,
            )

            validate_raster_compatibility(expected, actual_metadata)

            values = dataset.read(band, masked=False)
            valid_mask = dataset.read_masks(band) > 0
            valid_count = int(np.count_nonzero(valid_mask))

            if valid_count == 0:
                raise ValueError("Raster contains no valid pixels.")

            valid_values = values[valid_mask]

            if not np.isfinite(valid_values).all():
                raise ValueError("Raster contains non-finite valid pixel values.")

            if value_range is not None:
                lower, upper = value_range
                if lower > upper:
                    raise ValueError("Invalid value_range: lower bound exceeds upper bound.")
                if np.any(valid_values < lower) or np.any(valid_values > upper):
                    raise ValueError(
                        f"Valid raster pixels must be within [{lower}, {upper}]."
                    )

            if allowed_values is not None:
                observed = set(np.unique(valid_values).tolist())
                unexpected = observed - allowed_values
                if unexpected:
                    raise ValueError(
                        f"Raster contains unsupported pixel values: {sorted(unexpected)}"
                    )

            return {
                "path": str(path.resolve()),
                "band": band,
                "width": dataset.width,
                "height": dataset.height,
                "crs": actual_crs,
                "valid_pixels": valid_count,
                "invalid_pixels": int(valid_mask.size - valid_count),
                "minimum": float(valid_values.min()),
                "maximum": float(valid_values.max()),
                "nodata": dataset.nodata,
                "status": "valid",
            }

    except rasterio.errors.RasterioError as exc:
        raise ValueError(f"Unable to read raster file: {exc}") from exc

