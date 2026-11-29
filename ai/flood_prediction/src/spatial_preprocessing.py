import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize


PROBABILITY_PATH = Path(
    "data/processed/chennai/sentinel1/gcc/inference/flood_probability.tif"
)
FLOOD_MASK_PATH = Path(
    "data/processed/chennai/sentinel1/gcc/inference/flood_mask.tif"
)
CONTEXT_PATH = Path(
    "data/processed/chennai/spatial_refinement/spatial_context_mask_v2.tif"
)
BOUNDARY_PATH = Path(
    "data/processed/chennai/aoi/gcc_boundary_2025_utm44n.geojson"
)

OUTPUT_DIR = Path("data/processed/chennai/spatial_preprocessing")
OUTPUT_RASTER = OUTPUT_DIR / "chennai_spatial_features_v1.tif"
OUTPUT_METADATA = OUTPUT_DIR / "chennai_spatial_features_v1_metadata.json"

NODATA = -9999.0


def validate_grid(reference, candidate, candidate_name):
    checks = {
        "CRS": reference.crs == candidate.crs,
        "width": reference.width == candidate.width,
        "height": reference.height == candidate.height,
        "transform": reference.transform == candidate.transform,
    }

    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(
            f"{candidate_name} does not match reference grid: {failed}"
        )


def main():
    required = [
        PROBABILITY_PATH,
        FLOOD_MASK_PATH,
        CONTEXT_PATH,
        BOUNDARY_PATH,
    ]

    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing input files: {missing}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with (
        rasterio.open(PROBABILITY_PATH) as probability_src,
        rasterio.open(FLOOD_MASK_PATH) as flood_src,
        rasterio.open(CONTEXT_PATH) as context_src,
    ):
        validate_grid(probability_src, flood_src, "Flood mask")
        validate_grid(probability_src, context_src, "Context mask")

        probability = probability_src.read(1)
        flood_mask = flood_src.read(1)
        context_mask = context_src.read(1)

        probability_valid = probability_src.read_masks(1) > 0
        flood_valid = flood_src.read_masks(1) > 0
        context_valid = context_src.read_masks(1) > 0

        if not np.all(np.isfinite(probability[probability_valid])):
            raise ValueError("Probability raster contains non-finite valid values.")

        valid_probabilities = probability[probability_valid]
        if np.any((valid_probabilities < 0) | (valid_probabilities > 1)):
            raise ValueError("Valid probabilities must be between 0 and 1.")

        if not set(np.unique(flood_mask[flood_valid])).issubset({0, 1}):
            raise ValueError("Unexpected values found in valid flood mask.")

        if not set(np.unique(context_mask[context_valid])).issubset(
            {0, 1, 2, 3, 4}
        ):
            raise ValueError("Unexpected values found in valid context mask.")

        boundary = gpd.read_file(BOUNDARY_PATH)

        if boundary.empty:
            raise ValueError("GCC boundary file is empty.")

        if boundary.crs is None:
            raise ValueError("GCC boundary has no CRS.")

        boundary = boundary.to_crs(probability_src.crs)
        boundary = boundary[boundary.geometry.notna() & ~boundary.geometry.is_empty]

        if boundary.empty:
            raise ValueError("No usable GCC boundary geometries found.")

        if not boundary.geometry.is_valid.all():
            raise ValueError("Invalid GCC boundary geometries found.")

        shapes = [
            (geometry, 1)
            for geometry in boundary.geometry
        ]

        aoi_mask = rasterize(
            shapes,
            out_shape=(probability_src.height, probability_src.width),
            transform=probability_src.transform,
            fill=0,
            dtype="uint8",
            all_touched=False,
        ).astype(bool)

        common_valid = (
            probability_valid
            & flood_valid
            & context_valid
            & aoi_mask
        )

        if not np.any(common_valid):
            raise ValueError("No common valid pixels inside the GCC boundary.")

        features = np.full(
            (3, probability_src.height, probability_src.width),
            NODATA,
            dtype=np.float32,
        )

        features[0, common_valid] = probability[common_valid]
        features[1, common_valid] = flood_mask[common_valid].astype(np.float32)
        features[2, common_valid] = context_mask[common_valid].astype(np.float32)

        profile = probability_src.profile.copy()
        profile.update(
            driver="GTiff",
            count=3,
            dtype="float32",
            nodata=NODATA,
            compress="deflate",
            predictor=3,
            tiled=True,
        )

        with rasterio.open(OUTPUT_RASTER, "w", **profile) as dst:
            dst.write(features)
            dst.write_mask(common_valid.astype("uint8") * 255)

            dst.set_band_description(1, "model1_flood_probability")
            dst.set_band_description(2, "model1_flood_mask")
            dst.set_band_description(3, "spatial_context_class")

            dst.update_tags(
                product="ResQTwin spatial preprocessing feature stack",
                version="1.0",
                study_area="Greater Chennai Corporation",
                probability_interpretation="Model 1 segmentation output; not future flood probability",
                terrain_features="Not included; DEM deferred",
                rainfall_features="Not included; spatial rainfall pipeline pending",
            )

        metadata = {
            "product": "ResQTwin spatial preprocessing feature stack",
            "version": "1.0",
            "study_area": "Greater Chennai Corporation, Chennai",
            "crs": str(probability_src.crs),
            "width": probability_src.width,
            "height": probability_src.height,
            "resolution": list(probability_src.res),
            "transform": list(probability_src.transform),
            "nodata": NODATA,
            "aoi_boundary": str(BOUNDARY_PATH),
            "inputs": {
                "probability": str(PROBABILITY_PATH),
                "flood_mask": str(FLOOD_MASK_PATH),
                "context_mask": str(CONTEXT_PATH),
            },
            "bands": [
                {
                    "band": 1,
                    "name": "model1_flood_probability",
                    "meaning": "Existing U-Net segmentation score; not a forecast probability",
                },
                {
                    "band": 2,
                    "name": "model1_flood_mask",
                    "meaning": "Existing binary U-Net flood classification",
                },
                {
                    "band": 3,
                    "name": "spatial_context_class",
                    "meaning": "Existing spatial context class, values 0-4",
                },
            ],
            "pixel_counts": {
                "total_grid_pixels": int(probability.size),
                "probability_valid": int(np.count_nonzero(probability_valid)),
                "flood_mask_valid": int(np.count_nonzero(flood_valid)),
                "context_mask_valid": int(np.count_nonzero(context_valid)),
                "inside_gcc_boundary": int(np.count_nonzero(aoi_mask)),
                "common_valid_inside_gcc": int(np.count_nonzero(common_valid)),
                "excluded_inside_gcc": int(
                    np.count_nonzero(aoi_mask & ~(
                        probability_valid & flood_valid & context_valid
                    ))
                ),
            },
            "probability_range_on_valid_input": {
                "minimum": float(valid_probabilities.min()),
                "maximum": float(valid_probabilities.max()),
            },
            "limitations": [
                "This is a preprocessing feature stack, not a flood forecast.",
                "No DEM-derived terrain features are included.",
                "No spatial rainfall features are included.",
                "Model 1 probabilities are not calibrated future flood probabilities.",
                "The output is restricted to common valid pixels inside the GCC boundary.",
            ],
            "output_raster": str(OUTPUT_RASTER),
        }

        with OUTPUT_METADATA.open("w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=2)

    print("Spatial preprocessing completed successfully.")
    print("Feature raster:", OUTPUT_RASTER)
    print("Metadata:", OUTPUT_METADATA)
    print("Common valid GCC pixels:", metadata["pixel_counts"]["common_valid_inside_gcc"])
    print("Output bands: 3")


if __name__ == "__main__":
    main()
