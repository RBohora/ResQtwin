
from app.services.human_layer import build_human_layer


def test_human_layer_never_calculates_combined_probability():
    result = build_human_layer(
        satellite_assessment={},
        environmental_assessment={},
        fusion={
            "overall_status": "both_sources_available",
            "satellite_inundation": {"availability": "available"},
            "environmental_risk": {},
        },
    )

    assert result["overall_flood_probability"] is None
    assert "not a calibrated flood probability" in " ".join(
        result["cautions"]
    )


def test_unavailable_environmental_data_is_not_zero_risk():
    result = build_human_layer(
        satellite_assessment={},
        environmental_assessment={
            "environmental_risk_score": None,
            "risk_category": "unavailable",
        },
        fusion={
            "overall_status": "satellite_only",
            "satellite_inundation": {"availability": "available"},
            "environmental_risk": {},
        },
    )

    assert any(
        "not be interpreted as zero risk" in caution
        for caution in result["cautions"]
    )


def test_zero_detected_pixels_does_not_claim_no_flooding():
    result = build_human_layer(
        satellite_assessment={},
        environmental_assessment={},
        fusion={
            "overall_status": "both_sources_available",
            "satellite_inundation": {
                "availability": "available",
                "flooded_pixel_count": 0,
                "valid_pixel_count": 1000,
                "flooded_pixel_fraction": 0.0,
                "threshold": 0.80,
                "acquisition_timestamp": None,
            },
            "environmental_risk": {},
        },
    )

    assert any(
        "does not prove that flooding is absent" in caution
        for caution in result["cautions"]
    )


def test_human_layer_preserves_fusion_status():
    result = build_human_layer(
        satellite_assessment={},
        environmental_assessment={},
        fusion={
            "overall_status": "temporal_validation_required",
            "satellite_inundation": {},
            "environmental_risk": {},
        },
    )

    assert result["overall_status"] == "temporal_validation_required"
