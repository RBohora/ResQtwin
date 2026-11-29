
from unittest.mock import patch

import pytest

from app.services import ai_orchestrator


def test_orchestrator_imports():
    assert callable(ai_orchestrator.run_ai_assessment)


def test_orchestrator_stops_if_satellite_inference_fails():
    with patch(
        "app.services.ai_orchestrator.run_ai_inference",
        side_effect=RuntimeError("Test inference failure"),
    ):
        with pytest.raises(RuntimeError, match="Test inference failure"):
            ai_orchestrator.run_ai_assessment(
                input_raster="test.tif",
                latitude=13.0827,
                longitude=80.2707,
            )


def test_orchestrator_does_not_continue_with_demo_result():
    with patch(
        "app.services.ai_orchestrator.run_ai_inference",
        return_value={
            "status": "demo_success",
            "message": "Demo only",
        },
    ):
        with pytest.raises(RuntimeError):
            ai_orchestrator.run_ai_assessment(
                input_raster="test.tif",
                latitude=13.0827,
                longitude=80.2707,
            )
