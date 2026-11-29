import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from app.services.flood_hotspot_service import build_flood_hotspot_geojson


class FloodHotspotServiceTests(unittest.TestCase):
    def _write_raster(self, path, array, *, dtype, nodata=-9999):
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=array.shape[0],
            width=array.shape[1],
            count=1,
            dtype=dtype,
            crs="EPSG:32644",
            transform=from_origin(500000, 1440000, 10, 10),
            nodata=nodata,
        ) as dst:
            dst.write(array.astype(dtype), 1)

    def test_hotspots_are_grouped_from_saved_mask_and_attach_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            mask = np.zeros((100, 100), dtype=np.float32)
            probability = np.full((100, 100), 0.15, dtype=np.float32)
            context = np.zeros((100, 100), dtype=np.uint8)

            # Four 500 m cells: critical (20%), high (8%), moderate (2%), none.
            # Each cell contains 50 x 50 = 2,500 pixels.
            mask[0:10, 0:50] = 1.0
            probability[0:10, 0:50] = 0.95
            context[0:5, 0:20] = 2
            context[5:10, 0:20] = 3

            mask[0:4, 50:100] = 1.0
            probability[0:4, 50:100] = 0.88
            context[0:2, 50:70] = 2

            mask[50:100, 0:1] = 1.0
            probability[50:100, 0:1] = 0.82

            self._write_raster(folder / "flood_mask.tif", mask, dtype="float32")
            self._write_raster(folder / "flood_probability.tif", probability, dtype="float32")
            self._write_raster(folder / "spatial_context_mask_v2.tif", context, dtype="uint8", nodata=255)
            (folder / "inference_metadata.json").write_text(
                json.dumps({"threshold": 0.8}), encoding="utf-8"
            )

            result = build_flood_hotspot_geojson(folder, "a" * 32, cell_size_m=500, limit=50)
            categories = {feature["properties"]["category"] for feature in result["features"]}
            self.assertIn("CRITICAL", categories)
            self.assertIn("HIGH", categories)
            self.assertIn("MODERATE", categories)
            self.assertTrue(result["metadata"]["spatial_context_available"])
            self.assertTrue(all(len(feature["geometry"]["coordinates"]) == 2 for feature in result["features"]))


    def test_uint8_mask_with_255_nodata_is_supported(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            mask = np.full((50, 50), 0, dtype=np.uint8)
            probability = np.full((50, 50), 0.1, dtype=np.float32)
            mask[0:10, 0:50] = 1
            probability[0:10, 0:50] = 0.9
            mask[49, 49] = 255
            probability[49, 49] = -9999

            self._write_raster(folder / "flood_mask.tif", mask, dtype="uint8", nodata=255)
            self._write_raster(folder / "flood_probability.tif", probability, dtype="float32", nodata=-9999)
            (folder / "inference_metadata.json").write_text(
                json.dumps({"threshold": 0.8}), encoding="utf-8"
            )

            result = build_flood_hotspot_geojson(folder, "c" * 32, cell_size_m=500, limit=50)
            self.assertEqual(result["metadata"]["returned_features"], 1)
            self.assertEqual(result["features"][0]["properties"]["category"], "CRITICAL")

    def test_no_flood_class_pixels_returns_empty_feature_collection(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            mask = np.zeros((50, 50), dtype=np.float32)
            probability = np.full((50, 50), 0.1, dtype=np.float32)
            self._write_raster(folder / "flood_mask.tif", mask, dtype="float32")
            self._write_raster(folder / "flood_probability.tif", probability, dtype="float32")
            (folder / "inference_metadata.json").write_text("{}", encoding="utf-8")
            result = build_flood_hotspot_geojson(folder, "b" * 32, cell_size_m=500, limit=50)
            self.assertEqual(result["features"], [])
            self.assertEqual(result["metadata"]["returned_features"], 0)


if __name__ == "__main__":
    unittest.main()
