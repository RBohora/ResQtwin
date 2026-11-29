"""Request-level tests for satellite evidence validation."""

import sys
import unittest
from datetime import datetime, timezone
from unittest.mock import call, patch

sys.path.insert(0, "ai/flood_prediction/src")

from prediction_engine.contracts import (
    ForecastHorizon,
    PredictionRequest,
    SatelliteEvidence,
)
from prediction_engine.grid import GCC_REFERENCE_GRID
from prediction_engine.validators import validate_prediction_request


class TestSatelliteRequestValidation(unittest.TestCase):

    def setUp(self):
        satellite = SatelliteEvidence(
            probability_path="probability.tif",
            mask_path="mask.tif",
            uncertainty_path=None,
            acquisition_time=datetime(2021, 11, 16, tzinfo=timezone.utc),
            metadata=GCC_REFERENCE_GRID,
        )

        self.request = PredictionRequest(
            issue_time=datetime(2026, 11, 19, tzinfo=timezone.utc),
            horizon=ForecastHorizon.H1,
            satellite=satellite,
        )

    @patch("prediction_engine.validators.inspect_raster_file")
    def test_both_satellite_rasters_are_inspected(self, inspect):
        accepted = validate_prediction_request(self.request)

        self.assertEqual(accepted, ["satellite"])
        self.assertEqual(
            inspect.call_args_list,
            [
                call(
                    "probability.tif",
                    GCC_REFERENCE_GRID,
                    value_range=(0.0, 1.0),
                ),
                call(
                    "mask.tif",
                    GCC_REFERENCE_GRID,
                    allowed_values={0, 1},
                ),
            ],
        )

    @patch("prediction_engine.validators.inspect_raster_file")
    def test_invalid_probability_raster_rejects_request(self, inspect):
        inspect.side_effect = ValueError("Invalid probability raster")

        with self.assertRaisesRegex(ValueError, "Invalid probability raster"):
            validate_prediction_request(self.request)

    @patch("prediction_engine.validators.inspect_raster_file")
    def test_invalid_mask_raster_rejects_request(self, inspect):
        inspect.side_effect = [
            {"status": "valid"},
            ValueError("Invalid flood mask"),
        ]

        with self.assertRaisesRegex(ValueError, "Invalid flood mask"):
            validate_prediction_request(self.request)


if __name__ == "__main__":
    unittest.main(verbosity=2)
