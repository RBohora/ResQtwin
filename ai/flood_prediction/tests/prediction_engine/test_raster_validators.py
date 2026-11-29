"""Tests for prediction-engine raster integrity validation."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

import sys
sys.path.insert(0, "ai/flood_prediction/src")

from prediction_engine.contracts import RasterMetadata
from prediction_engine.validators import inspect_raster_file


class TestRasterValidators(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.directory = Path(self.temp_dir.name)

        self.expected = RasterMetadata(
            crs="EPSG:32644",
            width=2,
            height=2,
            transform=(10, 0, 406107.94, 0, -10, 1463231.56),
            resolution_x=10,
            resolution_y=10,
            nodata=-9999,
        )

    def create_raster(self, filename, values, nodata=-9999):
        path = self.directory / filename

        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=values.shape[0],
            width=values.shape[1],
            count=1,
            dtype=values.dtype,
            crs="EPSG:32644",
            transform=from_origin(406107.94, 1463231.56, 10, 10),
            nodata=nodata,
        ) as dataset:
            dataset.write(values, 1)

        return path

    def test_missing_raster_is_rejected(self):
        with self.assertRaises(FileNotFoundError):
            inspect_raster_file(
                str(self.directory / "missing.tif"),
                self.expected,
            )

    def test_incompatible_dimensions_are_rejected(self):
        path = self.create_raster(
            "wrong_dimensions.tif",
            np.ones((3, 3), dtype=np.float32),
        )

        with self.assertRaisesRegex(ValueError, "dimensions"):
            inspect_raster_file(str(path), self.expected)

    def test_raster_with_no_valid_pixels_is_rejected(self):
        path = self.create_raster(
            "all_nodata.tif",
            np.full((2, 2), -9999, dtype=np.float32),
        )

        with self.assertRaisesRegex(ValueError, "no valid pixels"):
            inspect_raster_file(str(path), self.expected)

    def test_valid_raster_is_inspected(self):
        values = np.array(
            [[0.0, 0.5], [0.75, 1.0]],
            dtype=np.float32,
        )
        path = self.create_raster("valid.tif", values)

        result = inspect_raster_file(str(path), self.expected)

        self.assertEqual(result["status"], "valid")
        self.assertEqual(result["valid_pixels"], 4)
        self.assertEqual(result["minimum"], 0.0)
        self.assertEqual(result["maximum"], 1.0)


    def test_probability_outside_zero_to_one_is_rejected(self):
        values = np.array(
            [[0.0, 0.5], [1.01, 0.8]],
            dtype=np.float32,
        )
        path = self.create_raster("invalid_probability.tif", values)

        with self.assertRaisesRegex(ValueError, "within"):
            inspect_raster_file(
                str(path),
                self.expected,
                value_range=(0.0, 1.0),
            )

    def test_invalid_flood_mask_class_is_rejected(self):
        values = np.array(
            [[0, 1], [2, 0]],
            dtype=np.uint8,
        )
        path = self.create_raster("invalid_mask.tif", values, nodata=255)

        with self.assertRaisesRegex(ValueError, "unsupported pixel values"):
            inspect_raster_file(
                str(path),
                self.expected,
                allowed_values={0, 1},
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)


