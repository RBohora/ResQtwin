"""Standalone multi-horizon experimental flood-risk prediction engine."""
from datetime import timedelta
import json
from pathlib import Path

import numpy as np
import rasterio

from .contracts import AvailabilityStatus, ForecastHorizon, PredictionResult
from .scoring import (
    calculate_data_quality, calculate_rainfall_risk,
    calculate_uncertainty, classify_risk,
)
from .validators import validate_prediction_request

HORIZON_DURATION = {
    ForecastHorizon.H1: timedelta(hours=1),
    ForecastHorizon.H3: timedelta(hours=3),
    ForecastHorizon.H6: timedelta(hours=6),
}


def run_prediction(request, output_dir):
    """Generate one horizon-specific scenario; actual lead time is recorded."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        accepted = validate_prediction_request(request)
    except (ValueError, TypeError) as exc:
        return PredictionResult(request.horizon, AvailabilityStatus.REJECTED, str(exc))

    rainfall = request.rainfall
    if rainfall is None or not rainfall.is_forecast:
        return PredictionResult(
            request.horizon, AvailabilityStatus.UNAVAILABLE,
            "A validated spatial rainfall forecast is required.",
        )

    representation = getattr(rainfall.spatial_representation, "value",
                              rainfall.spatial_representation)
    if representation not in {"native_grid", "interpolated_grid"}:
        return PredictionResult(
            request.horizon, AvailabilityStatus.UNAVAILABLE,
            "Point-sampled rainfall cannot support a continuous spatial raster.",
            warnings=("Point samples are retained as evidence, not a continuous surface.",),
        )

    if rainfall.valid_time <= request.issue_time:
        return PredictionResult(
            request.horizon, AvailabilityStatus.UNAVAILABLE,
            "Forecast valid_time must be later than its issue/retrieval time.",
        )

    actual_lead_hours = (
        rainfall.valid_time - request.issue_time
    ).total_seconds() / 3600.0
    nominal_lead_hours = HORIZON_DURATION[request.horizon].total_seconds() / 3600.0
    lead_delta = actual_lead_hours - nominal_lead_hours
    temporal_warning = None
    if abs(lead_delta) > 1e-6:
        temporal_warning = (
            f"Source valid time is {actual_lead_hours:.3f} hours after retrieval; "
            f"the filename horizon is {nominal_lead_hours:.1f} hours. "
            "The source snapshot is retained as labelled evidence; this is not "
            "an exact nominal lead-time match."
        )

    expected_units = {"instantaneous_rate": "mm/hr"}
    if rainfall.temporal_semantics != "instantaneous_rate" or rainfall.units != "mm/hr":
        return PredictionResult(
            request.horizon, AvailabilityStatus.REJECTED,
            "This runner requires hourly precipitation represented as mm/hr instantaneous-equivalent rate.",
        )

    try:
        with rasterio.open(rainfall.raster_path) as src:
            values = src.read(1).astype(np.float32)
            valid_mask = src.read_masks(1) > 0
            profile = src.profile.copy()

        if not valid_mask.any():
            raise ValueError("Rainfall raster contains no valid pixels.")
        if not np.isfinite(values[valid_mask]).all() or np.any(values[valid_mask] < 0):
            raise ValueError("Rainfall raster has non-finite or negative valid values.")

        risk_score = calculate_rainfall_risk(values, valid_mask)
        risk_category = classify_risk(risk_score)
        uncertainty = calculate_uncertainty(
            valid_mask, terrain_available=False, drainage_available=False,
            training_validation_available=False,
        )
        data_quality = calculate_data_quality(valid_mask)

        prefix = f"gcc_flood_risk_{request.horizon.value}"
        paths = {
            "risk_score": output_dir / f"{prefix}_risk_score.tif",
            "risk_category": output_dir / f"{prefix}_risk_category.tif",
            "uncertainty": output_dir / f"{prefix}_uncertainty.tif",
            "data_quality": output_dir / f"{prefix}_data_quality.tif",
            "metadata": output_dir / f"{prefix}_metadata.json",
        }
        float_profile = profile.copy()
        float_profile.update(driver="GTiff", count=1, dtype="float32",
                             nodata=-9999.0, compress="deflate")
        category_profile = profile.copy()
        category_profile.update(driver="GTiff", count=1, dtype="uint8",
                                nodata=255, compress="deflate")

        for key, array in (("risk_score", risk_score), ("uncertainty", uncertainty)):
            output = np.where(valid_mask, array, -9999.0).astype(np.float32)
            with rasterio.open(paths[key], "w", **float_profile) as dst:
                dst.write(output, 1)
                dst.set_band_description(
                    1, "Experimental rainfall risk index" if key == "risk_score"
                    else "Evidence limitation index, not probability"
                )
                dst.write_mask(valid_mask.astype(np.uint8) * 255)

        category_output = np.where(valid_mask, risk_category, 255).astype(np.uint8)
        with rasterio.open(paths["risk_category"], "w", **category_profile) as dst:
            dst.write(category_output, 1)
            dst.set_band_description(1, "0 unavailable, 1 low, 2 moderate, 3 high, 4 very high")
            dst.write_mask(valid_mask.astype(np.uint8) * 255)

        with rasterio.open(paths["data_quality"], "w", **category_profile) as dst:
            dst.write(np.where(valid_mask, data_quality, 255).astype(np.uint8), 1)
            dst.set_band_description(1, "0 unavailable, 1 valid")
            dst.write_mask(valid_mask.astype(np.uint8) * 255)

        valid_values = values[valid_mask]
        all_zero = bool(np.allclose(valid_values, 0.0))
        warnings = [
            "Experimental uncalibrated rainfall-risk index; not flood probability.",
            "Terrain, drainage, rivers and waterbody inputs are not incorporated.",
            "Forecast surface is interpolated from nine forecast grid-centre points.",
            "Interpolation does not create native 10 m meteorological resolution.",
            "No independent local flood validation or calibration is available.",
        ]
        if all_zero:
            warnings.append(
                "NO_RAINFALL_SIGNAL: all source sample values are zero; zero index "
                "does not establish absence of flood risk."
            )
        if temporal_warning:
            warnings.append(temporal_warning)

        metadata = {
            "engine_version": "0.1.1",
            "forecast_horizon_label": request.horizon.value,
            "issue_or_retrieval_time": request.issue_time.isoformat(),
            "source_valid_time": rainfall.valid_time.isoformat(),
            "actual_lead_hours_from_retrieval": round(actual_lead_hours, 6),
            "nominal_horizon_hours": nominal_lead_hours,
            "input_source": rainfall.source_id,
            "input_units": rainfall.units,
            "input_temporal_semantics": rainfall.temporal_semantics,
            "spatial_representation": representation,
            "interpolation_method": request.geographic_context.get("interpolation_method"),
            "source_point_count": request.geographic_context.get("source_point_count"),
            "source_forecast_file": request.geographic_context.get("source_forecast_file"),
            "source_retrieved_at": request.geographic_context.get("source_retrieved_at"),
            "rainfall_min_mm_hr": float(valid_values.min()),
            "rainfall_max_mm_hr": float(valid_values.max()),
            "all_valid_rainfall_zero": all_zero,
            "valid_pixel_count": int(valid_mask.sum()),
            "total_pixel_count": int(valid_mask.size),
            "valid_pixel_fraction": float(valid_mask.mean()),
            "score_definition": "min(rainfall_mm_hr / 50.0 * 100, 100); experimental uncalibrated index, not flood probability",
            "category_thresholds": {
                "low": "0 to <25", "moderate": "25 to <50",
                "high": "50 to <75", "very_high": "75 to 100",
            },
            "uncertainty_definition": "Evidence limitation index; default 55 because terrain, drainage and local validation are absent.",
            "status_interpretation": "CONDITIONAL_EXPERIMENTAL_SCENARIO",
            "warnings": warnings,
            "limitations": [
                "Nine sampled forecast locations only; native cell boundaries unavailable.",
                "Interpolation is a display/analysis surface, not a native weather grid.",
                "Zero rainfall signal does not imply zero flood risk.",
                "No DEM, drainage, river, waterbody, soil, imperviousness or hydraulic routing inputs.",
                "Not a calibrated flood probability, water-depth estimate or inundation boundary.",
                "Forecast snapshot is historical and not an operational current forecast.",
            ],
            "outputs": {key: str(value) for key, value in paths.items()},
        }
        paths["metadata"].write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return PredictionResult(
            request.horizon, AvailabilityStatus.CONDITIONAL,
            "Experimental spatial rainfall-risk scenario generated; not a calibrated flood forecast.",
            str(paths["risk_score"]), str(paths["risk_category"]),
            str(paths["uncertainty"]), str(paths["data_quality"]),
            str(paths["metadata"]), tuple(warnings),
        )
    except (ValueError, OSError, rasterio.errors.RasterioError) as exc:
        return PredictionResult(
            request.horizon, AvailabilityStatus.REJECTED,
            f"Prediction generation failed: {exc}",
        )


def run_all_horizons(requests, output_root):
    expected = {ForecastHorizon.H1, ForecastHorizon.H3, ForecastHorizon.H6}
    supplied = {request.horizon for request in requests}
    if len(supplied) != len(requests) or supplied != expected:
        raise ValueError("Exactly one request for each 1h, 3h and 6h horizon is required.")
    return {
        request.horizon.value: run_prediction(request, Path(output_root) / request.horizon.value)
        for request in requests
    }
