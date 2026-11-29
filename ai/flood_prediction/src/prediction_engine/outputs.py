"""Export helpers for prediction-engine spatial outputs."""

import json
from pathlib import Path

import rasterio
from rasterio.features import shapes
from shapely.geometry import mapping, shape


def export_risk_geojson(category_raster, output_path, metadata=None):
    """Export contiguous valid risk-category regions as GeoJSON features."""

    category_raster = Path(category_raster)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(category_raster) as src:
        categories = src.read(1)
        valid = (src.read_masks(1) > 0) & (categories != 255)
        transform = src.transform
        crs = src.crs

        features = []

        for geometry, value in shapes(
            categories,
            mask=valid,
            transform=transform,
            connectivity=8,
        ):
            category = int(value)

            features.append({
                "type": "Feature",
                "geometry": geometry,
                "properties": {
                    "risk_category_code": category,
                    "risk_category": {
                        0: "unavailable",
                        1: "low",
                        2: "moderate",
                        3: "high",
                        4: "very_high",
                    }.get(category, "unknown"),
                    "risk_interpretation": (
                        "Experimental uncalibrated rainfall-risk index"
                    ),
                },
            })

    document = {
        "type": "FeatureCollection",
        "name": output_path.stem,
        "crs": {
            "type": "name",
            "properties": {"name": str(crs)},
        },
        "features": features,
        "metadata": metadata or {},
    }

    output_path.write_text(
        json.dumps(document, indent=2),
        encoding="utf-8",
    )

    return {
        "path": str(output_path),
        "feature_count": len(features),
        "crs": str(crs),
    }


def validate_prediction_outputs(output_dir, horizon):
    """Check that all required raster and metadata files exist and open."""

    output_dir = Path(output_dir)
    prefix = f"gcc_flood_risk_{horizon}"

    required = {
        "risk_score": output_dir / f"{prefix}_risk_score.tif",
        "risk_category": output_dir / f"{prefix}_risk_category.tif",
        "uncertainty": output_dir / f"{prefix}_uncertainty.tif",
        "data_quality": output_dir / f"{prefix}_data_quality.tif",
        "metadata": output_dir / f"{prefix}_metadata.json",
    }

    missing = [
        str(path) for path in required.values() if not path.is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Required prediction outputs are missing: " + ", ".join(missing)
        )

    raster_info = {}

    for name, path in required.items():
        if name == "metadata":
            continue

        with rasterio.open(path) as src:
            if src.count != 1:
                raise ValueError(f"{name} must contain exactly one band.")

            raster_info[name] = {
                "width": src.width,
                "height": src.height,
                "crs": str(src.crs),
                "transform": tuple(src.transform)[:6],
                "valid_pixels": int((src.read_masks(1) > 0).sum()),
            }

    metadata = json.loads(required["metadata"].read_text(encoding="utf-8"))

    return {
        "status": "valid",
        "horizon": horizon,
        "rasters": raster_info,
        "metadata": metadata,
    }
