
from typing import Any


def _get(data: Any, key: str, default: Any = None) -> Any:
    """
    Safely read a field from either a dictionary or a Pydantic model.
    """
    if data is None:
        return default

    if isinstance(data, dict):
        return data.get(key, default)

    return getattr(data, key, default)


def build_human_layer(
    satellite_assessment: Any,
    environmental_assessment: Any,
    fusion: Any,
) -> dict[str, Any]:
    """
    Convert technical AI assessments into cautious, human-readable
    decision-support information.

    Important:
    - Does not calculate a combined flood probability.
    - Does not interpret unavailable data as zero risk.
    - Does not treat satellite pixel percentages as city-wide flood coverage.
    - Does not issue evacuation instructions.
    """

    overall_status = _get(
        fusion,
        "overall_status",
        "insufficient_data",
    )

    satellite = _get(
        fusion,
        "satellite_inundation",
        {},
    ) or {}

    environmental = _get(
        fusion,
        "environmental_risk",
        {},
    ) or {}

    # Satellite assessment details
    flooded_pixel_count = _get(
        satellite,
        "flooded_pixel_count",
    )

    valid_pixel_count = _get(
        satellite,
        "valid_pixel_count",
    )

    flooded_pixel_fraction = _get(
        satellite,
        "flooded_pixel_fraction",
    )

    threshold = _get(
        satellite,
        "threshold",
    )

    acquisition_timestamp = (
        _get(satellite, "acquisition_timestamp")
        or _get(satellite_assessment, "acquisition_timestamp")
    )

    # Environmental assessment details
    environmental_score = _get(
        environmental_assessment,
        "environmental_risk_score",
        _get(environmental, "environmental_risk_score"),
    )

    risk_category = _get(
        environmental_assessment,
        "risk_category",
        _get(environmental, "risk_category", "unavailable"),
    )

    # Human-readable explanations
    observations = []
    cautions = []

    if flooded_pixel_count is not None:
        observations.append(
            f"The satellite model detected {flooded_pixel_count} "
            "pixels above its flood-detection threshold."
        )

        if valid_pixel_count:
            observations.append(
                f"The processed raster contains {valid_pixel_count} "
                "valid pixels."
            )

        if flooded_pixel_fraction is not None:
            percentage = flooded_pixel_fraction * 100

            observations.append(
                f"Detected pixels represent {percentage:.2f}% "
                "of the valid pixels in the processed satellite raster."
            )

        if flooded_pixel_count == 0:
            cautions.append(
                "No valid satellite pixels met the detection threshold; "
                "this does not prove that flooding is absent."
            )

    else:
        observations.append(
            "Satellite inundation details are unavailable."
        )

    if threshold is not None:
        observations.append(
            f"The satellite detection threshold was {threshold}."
        )

    if environmental_score is not None:
        observations.append(
            f"The environmental assessment returned a score of "
            f"{environmental_score} with a risk category of "
            f"{risk_category}."
        )

        cautions.append(
            "The environmental risk score is an experimental indicator, "
            "not a calibrated flood probability."
        )
    else:
        observations.append(
            "An environmental risk score is currently unavailable."
        )

        cautions.append(
            "Unavailable environmental data must not be interpreted "
            "as zero risk."
        )

    # Data freshness and temporal limitations
    if acquisition_timestamp:
        observations.append(
            f"The satellite acquisition timestamp is "
            f"{acquisition_timestamp}."
        )
    else:
        cautions.append(
            "The satellite acquisition timestamp is unavailable. "
            "The age of the imagery cannot currently be confirmed."
        )

    cautions.append(
        "The detected pixel percentage describes the processed "
        "satellite raster, not the percentage of Chennai that is flooded."
    )

    cautions.append(
        "The environmental risk score is not a calibrated flood "
        "probability and must not be interpreted as one."
    )

    cautions.append(
        "Satellite and environmental observations may represent "
        "different observation times; temporal alignment must be reviewed."
    )

    cautions.append(
        "This system provides decision support and does not issue "
        "evacuation orders. Follow instructions from authorised "
        "local emergency services."
    )

    # Recommended review actions
    recommended_actions = [
        "Review the satellite flood-detection output and its spatial extent.",
        "Check current official rainfall and weather warnings.",
        "Verify nearby water levels using available official reports.",
        "Confirm the observation timestamps before making operational decisions.",
    ]

    return {
        "overall_status": overall_status,
        "summary": (
            "ResQTwin provides separate satellite and environmental "
            "assessments to support flood-response decisions. "
            "The results require contextual and temporal validation."
        ),
        "satellite_observations": observations,
        "environmental_risk": {
            "score": environmental_score,
            "category": risk_category,
            "interpretation": (
                "Experimental environmental indicator; "
                "not a calibrated flood probability."
            ),
        },
        "cautions": list(dict.fromkeys(cautions)),
        "recommended_actions": recommended_actions,
        "decision_notice": (
            "This output is for decision support only. "
            "It is not an evacuation order or a substitute for "
            "instructions from authorised emergency services."
        ),
        "overall_flood_probability": None,
    }
