"""Availability decisions for experimental forecast horizons."""

from datetime import timedelta

from .contracts import (
    AvailabilityStatus,
    ForecastHorizon,
    PredictionRequest,
    PredictionResult,
)
from .validators import validate_prediction_request


HORIZON_DURATION = {
    ForecastHorizon.H1: timedelta(hours=1),
    ForecastHorizon.H3: timedelta(hours=3),
    ForecastHorizon.H6: timedelta(hours=6),
}


def assess_availability(request: PredictionRequest) -> PredictionResult:
    """Determine whether a requested horizon has eligible spatial rainfall."""

    try:
        accepted = validate_prediction_request(request)
    except (ValueError, TypeError) as exc:
        return PredictionResult(
            horizon=request.horizon,
            status=AvailabilityStatus.REJECTED,
            reason=str(exc),
        )

    if request.rainfall is None:
        return PredictionResult(
            horizon=request.horizon,
            status=AvailabilityStatus.UNAVAILABLE,
            reason="No validated spatial rainfall input was supplied.",
            warnings=("Missing spatial rainfall forecast.",),
        )

    rainfall = request.rainfall

    if rainfall.spatial_representation != "native_grid":
        return PredictionResult(
            horizon=request.horizon,
            status=AvailabilityStatus.UNAVAILABLE,
            reason=(
                "Point-sampled rainfall cannot support continuous "
                "spatial risk raster generation."
            ),
            warnings=(
                "Point samples are retained as evidence, not "
                "a continuous rainfall surface.",
            ),
        )

    if not rainfall.is_forecast:
        return PredictionResult(
            horizon=request.horizon,
            status=AvailabilityStatus.UNAVAILABLE,
            reason="Historical rainfall cannot support a future forecast horizon.",
            warnings=("Historical rainfall is supporting evidence only.",),
        )

    target_time = request.issue_time + HORIZON_DURATION[request.horizon]

    if rainfall.valid_time != target_time:
        return PredictionResult(
            horizon=request.horizon,
            status=AvailabilityStatus.UNAVAILABLE,
            reason=(
                f"Rainfall valid time must exactly match requested target "
                f"{target_time.isoformat()}."
            ),
            warnings=("Forecast valid time does not match the requested horizon.",),
        )

    if rainfall.temporal_semantics == "interval_accumulation":
        if rainfall.valid_start_time != request.issue_time:
            return PredictionResult(
                horizon=request.horizon,
                status=AvailabilityStatus.UNAVAILABLE,
                reason="Accumulation interval must start at prediction issue time.",
                warnings=("Incomplete or mismatched accumulation interval.",),
            )

    return PredictionResult(
        horizon=request.horizon,
        status=AvailabilityStatus.CONDITIONAL,
        reason=(
            "Spatial rainfall forecast passed initial metadata and "
            "temporal checks. Spatial coverage and raster contents "
            "must still be verified before scenario generation."
        ),
        warnings=(
            "Conditional availability is not confirmation of forecast quality.",
            f"Accepted supporting inputs: {', '.join(accepted)}",
        ),
    )
