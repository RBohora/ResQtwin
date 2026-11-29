"""Request-level tests for rainfall raster validation."""

import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.transform import from_origin

sys.path.insert(0, "ai/flood_prediction/src")

from prediction_engine.contracts import (
    AvailabilityStatus,
    ForecastHorizon,
    SpatialRepresentation,
    PredictionRequest,
    RainfallEvidence,
    RasterMetadata,
    SpatialRepresentation,
)
from prediction_engine.validators import validate_prediction_request
from prediction_engine.availability import assess_availability
from prediction_engine.engine import run_prediction


class TestRainfallRequestValidation(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.path = Path(self.temp_dir.name) / "rainfall.tif"

        self.grid = RasterMetadata(
            crs="EPSG:32644",
            width=2,
            height=2,
            transform=(10, 0, 406107.94, 0, -10, 1463231.56),
            resolution_x=10,
            resolution_y=10,
            nodata=-9999,
        )

        self.issue_time = datetime(2026, 11, 19, tzinfo=timezone.utc)

    def create_raster(self, values):
        with rasterio.open(
            self.path,
            "w",
            driver="GTiff",
            height=2,
            width=2,
            count=1,
            dtype="float32",
            crs="EPSG:32644",
            transform=from_origin(406107.94, 1463231.56, 10, 10),
            nodata=-9999,
        ) as dataset:
            dataset.write(np.asarray(values, dtype=np.float32), 1)

    def make_request(self, spatial_representation=SpatialRepresentation.NATIVE_GRID):
        rainfall = RainfallEvidence(
            raster_path=str(self.path),
            source_id="synthetic_test_forecast",
            units="mm/hr",
            temporal_semantics="instantaneous_rate",
            issue_time=self.issue_time,
            valid_time=datetime(2026, 11, 19, 1, tzinfo=timezone.utc),
            metadata=self.grid,
            is_forecast=True,
            spatial_representation=spatial_representation,
        )

        return PredictionRequest(
            issue_time=self.issue_time,
            horizon=ForecastHorizon.H1,
            rainfall=rainfall,
        )

    @patch("prediction_engine.validators.GCC_REFERENCE_GRID")
    def test_valid_rainfall_raster_is_accepted(self, reference_grid):
        reference_grid.__class__ = self.grid.__class__
        reference_grid.crs = self.grid.crs
        reference_grid.width = self.grid.width
        reference_grid.height = self.grid.height
        reference_grid.transform = self.grid.transform
        reference_grid.resolution_x = self.grid.resolution_x
        reference_grid.resolution_y = self.grid.resolution_y
        reference_grid.nodata = self.grid.nodata

        self.create_raster([[0.0, 1.2], [2.5, 0.4]])

        accepted = validate_prediction_request(self.make_request())

        self.assertEqual(accepted, ["rainfall"])

    @patch("prediction_engine.validators.GCC_REFERENCE_GRID")
    def test_negative_rainfall_is_rejected(self, reference_grid):
        reference_grid.__class__ = self.grid.__class__
        reference_grid.crs = self.grid.crs
        reference_grid.width = self.grid.width
        reference_grid.height = self.grid.height
        reference_grid.transform = self.grid.transform
        reference_grid.resolution_x = self.grid.resolution_x
        reference_grid.resolution_y = self.grid.resolution_y
        reference_grid.nodata = self.grid.nodata

        self.create_raster([[0.0, 1.2], [-0.1, 0.4]])

        with self.assertRaisesRegex(ValueError, "within"):
            validate_prediction_request(self.make_request())


    @patch("prediction_engine.validators.GCC_REFERENCE_GRID")
    def test_point_samples_are_not_accepted_as_continuous_spatial_forecast(self, reference_grid):
        reference_grid.__class__ = self.grid.__class__
        reference_grid.crs = self.grid.crs
        reference_grid.width = self.grid.width
        reference_grid.height = self.grid.height
        reference_grid.transform = self.grid.transform
        reference_grid.resolution_x = self.grid.resolution_x
        reference_grid.resolution_y = self.grid.resolution_y
        reference_grid.nodata = self.grid.nodata

        self.create_raster([[0.0, 1.2], [2.5, 0.4]])
        request = self.make_request(SpatialRepresentation.POINT_SAMPLES)

        availability = assess_availability(request)
        self.assertEqual(availability.status, AvailabilityStatus.UNAVAILABLE)
        self.assertIn("Point-sampled rainfall", availability.reason)

        result = run_prediction(request, Path(self.temp_dir.name) / "output")
        self.assertEqual(result.status, AvailabilityStatus.UNAVAILABLE)
        self.assertIn("Point-sampled rainfall", result.reason)
        self.assertIsNone(result.risk_score_path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
