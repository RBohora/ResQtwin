from __future__ import annotations

import importlib.util
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FUSION_PATH = Path(__file__).resolve().with_name("fusion_v1_2.py")


def load_fusion_module():
    if not FUSION_PATH.is_file():
        raise FileNotFoundError(f"Fusion 1.2 module not found: {FUSION_PATH}")
    spec = importlib.util.spec_from_file_location("fusion_v1_2_test", FUSION_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import {FUSION_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_raster(path: Path, array: np.ndarray, *, dtype: str, nodata, transform=Affine(10, 0, 406100, 0, -10, 1463200)):
    profile = {
        "driver": "GTiff",
        "height": array.shape[0],
        "width": array.shape[1],
        "count": 1,
        "dtype": dtype,
        "crs": "EPSG:32644",
        "transform": transform,
        "nodata": nodata,
        "compress": "deflate",
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(array.astype(dtype), 1)


class TestFusionV12Level1Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fusion = load_fusion_module()

    def make_inputs(self, root: Path):
        probability = root / "probability.tif"
        mask = root / "mask.tif"
        context = root / "context.tif"
        prob_array = np.array([[0.10, 0.90, 0.95], [0.20, 0.10, 0.90]], dtype=np.float32)
        mask_array = np.array([[0, 1, 1], [0, 0, 1]], dtype=np.uint8)
        context_array = np.array([[0, 1, 2], [0, 0, 3]], dtype=np.uint8)
        write_raster(probability, prob_array, dtype="float32", nodata=np.nan)
        write_raster(mask, mask_array, dtype="uint8", nodata=255)
        write_raster(context, context_array, dtype="uint8", nodata=255)
        satellite = {
            "probability_raster_path": str(probability),
            "mask_raster_path": str(mask),
            "inference_timestamp": datetime.now(timezone.utc).isoformat(),
            "acquisition_timestamp": None,
            "threshold": 0.80,
            "model_version": "resqtwin-unet-test-positive-weight-5",
            "crs": "EPSG:32644",
        }
        environment = {
            "prediction_timestamp": datetime.now(timezone.utc).isoformat(),
            "environmental_risk_score": 42.0,
            "risk_category": "moderate",
            "warnings": [],
            "missing_inputs": [],
        }
        return satellite, environment, context

    def test_level1_fusion_combines_source_reports_and_context(self):
        with tempfile.TemporaryDirectory() as directory:
            satellite, environment, context = self.make_inputs(Path(directory))
            result = self.fusion.fuse_assessments(
                satellite,
                environment,
                spatial_context_assessment={"categorical_mask_raster_path": str(context)},
            )

        self.assertEqual(result["overall_status"], "both_sources_available")
        self.assertEqual(result["fusion_version"], "1.2.0-proposed")
        self.assertEqual(result["spatial_context"]["availability"], "available")
        self.assertEqual(result["spatial_context"]["class_counts"]["0"], 3)
        self.assertEqual(result["spatial_context"]["class_counts"]["1"], 1)
        self.assertEqual(result["spatial_context"]["class_counts"]["2"], 1)
        self.assertEqual(result["spatial_context"]["class_counts"]["3"], 1)
        self.assertNotIn("combined_flood_probability", result)

    def test_base_level1_fusion_works_without_spatial_context(self):
        with tempfile.TemporaryDirectory() as directory:
            satellite, environment, _ = self.make_inputs(Path(directory))
            result = self.fusion.fuse_assessments(satellite, environment)
        self.assertEqual(result["overall_status"], "both_sources_available")
        self.assertNotIn("spatial_context", result)
        self.assertNotIn("combined_flood_probability", result)

    def test_grid_mismatch_is_rejected_for_context(self):
        with tempfile.TemporaryDirectory() as directory:
            satellite, environment, context = self.make_inputs(Path(directory))
            misaligned = Path(directory) / "misaligned.tif"
            with rasterio.open(context) as src:
                values = src.read(1)
                profile = src.profile.copy()
            profile["transform"] = profile["transform"] * Affine.translation(1, 0)
            with rasterio.open(misaligned, "w", **profile) as dst:
                dst.write(values, 1)
            with self.assertRaises(ValueError):
                self.fusion.fuse_assessments(
                    satellite,
                    environment,
                    spatial_context_assessment={"categorical_mask_raster_path": str(misaligned)},
                )

    def test_no_data_weather_is_not_treated_as_zero_risk(self):
        with tempfile.TemporaryDirectory() as directory:
            satellite, _, _ = self.make_inputs(Path(directory))
            unavailable_environment = {
                "prediction_timestamp": datetime.now(timezone.utc).isoformat(),
                "environmental_risk_score": None,
                "risk_category": "unavailable",
                "warnings": ["Weather source unavailable"],
                "missing_inputs": ["No valid weather observations"],
            }
            result = self.fusion.fuse_assessments(satellite, unavailable_environment)
        self.assertEqual(result["overall_status"], "satellite_only")
        self.assertIsNone(result["environmental_risk"]["environmental_risk_score"])
        self.assertIn("Weather source unavailable", result["warnings"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
