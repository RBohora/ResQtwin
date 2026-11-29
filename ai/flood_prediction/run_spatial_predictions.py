"""Build and run three horizon-specific interpolated rainfall scenarios.

The source GeoJSONs contain nine point samples each. The script uses IDW only
inside the convex hull of those points, records the interpolation limitation,
and does not claim native 10 m weather resolution.
"""
import argparse
import os
import json
import sys
from datetime import datetime
from pathlib import Path
from importlib.util import find_spec
from zoneinfo import ZoneInfo

# This utility can run independently of FastAPI. Prefer Rasterio's matching
# PROJ database over a different system/PostgreSQL PROJ installation.
rasterio_spec = find_spec("rasterio")
if rasterio_spec and rasterio_spec.origin:
    bundled_proj = Path(rasterio_spec.origin).resolve().parent / "proj_data"
    if (bundled_proj / "proj.db").is_file():
        os.environ["PROJ_DATA"] = str(bundled_proj)
        os.environ["PROJ_LIB"] = str(bundled_proj)

import numpy as np
import rasterio
from pyproj import Transformer
from scipy.spatial import ConvexHull, cKDTree
from shapely.geometry import MultiPoint, Point, mapping
from shapely.prepared import prep
from rasterio.transform import Affine
from rasterio.features import geometry_mask

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai.flood_prediction.src.prediction_engine.contracts import (
    ForecastHorizon, PredictionRequest, RainfallEvidence,
    RasterMetadata, SpatialRepresentation,
)
from ai.flood_prediction.src.prediction_engine.grid import GCC_REFERENCE_GRID
from ai.flood_prediction.src.prediction_engine.engine import run_all_horizons
from ai.flood_prediction.src.prediction_engine.outputs import export_risk_geojson

ROOT = Path.cwd()
BASE = ROOT / "data" / "processed" / "chennai"
EVIDENCE = BASE / "open_meteo_forecast_evidence_v1"
OUT = BASE / "spatial_prediction_scenarios_v1"
TZ = ZoneInfo("Asia/Kolkata")

HORIZONS = {
    "1h": (ForecastHorizon.H1, "open_meteo_1h_evidence.geojson"),
    "3h": (ForecastHorizon.H3, "open_meteo_3h_evidence.geojson"),
    "6h": (ForecastHorizon.H6, "open_meteo_6h_evidence.geojson"),
}


def parse_dt(value):
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=TZ)
    return dt


def read_source(path):
    doc = json.loads(path.read_text(encoding="utf-8"))
    features = doc.get("features", [])
    if len(features) != 9:
        raise ValueError(f"{path.name}: expected 9 point samples, found {len(features)}")
    lonlat, rainfall, probability, valid_times = [], [], [], set()
    for feature in features:
        if feature.get("geometry", {}).get("type") != "Point":
            raise ValueError("Only point forecast features are supported.")
        props = feature.get("properties", {})
        lon, lat = feature["geometry"]["coordinates"][:2]
        value = props.get("precipitation_mm")
        if value is None or float(value) < 0:
            raise ValueError("Missing or negative precipitation_mm value.")
        chance = props.get("precipitation_probability_percent")
        chance = float(chance) if chance is not None else np.nan
        if np.isfinite(chance) and not 0 <= chance <= 100:
            raise ValueError("Precipitation probability must be between 0 and 100.")
        lonlat.append((float(lon), float(lat)))
        rainfall.append(float(value))
        probability.append(chance)
        valid_times.add(props.get("valid_time"))
    if len(valid_times) != 1 or None in valid_times:
        raise ValueError("Each horizon file must contain exactly one valid_time.")
    rainfall = np.asarray(rainfall, dtype=np.float32)
    probability = np.asarray(probability, dtype=np.float32)
    # Expected rainfall is derived directly from the forecast amount and
    # precipitation probability; no synthetic day-to-day variation is added.
    expected_rainfall = np.where(
        np.isfinite(probability), rainfall * probability / 100.0, rainfall
    ).astype(np.float32)
    return (
        np.asarray(lonlat), rainfall, probability, expected_rainfall,
        parse_dt(valid_times.pop()),
    )


def make_interpolated_raster(path, points_lonlat, values, hull_polygon):
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:32644", always_xy=True)
    xs, ys = transformer.transform(points_lonlat[:, 0], points_lonlat[:, 1])
    sample_xy = np.column_stack([xs, ys])
    transform = Affine(*GCC_REFERENCE_GRID.transform)
    width, height = GCC_REFERENCE_GRID.width, GCC_REFERENCE_GRID.height
    nodata = -9999.0

    # Only pixels whose centres lie inside the convex hull of the nine samples
    # are considered supported. Everything outside remains nodata.
    projected_hull = MultiPoint(sample_xy).convex_hull
    profile = {
        "driver": "GTiff", "width": width, "height": height, "count": 1,
        "dtype": "float32", "crs": "EPSG:32644", "transform": transform,
        "nodata": nodata, "compress": "deflate",
    }
    tree = cKDTree(sample_xy)
    with rasterio.open(path, "w", **profile) as dst:
        for row_start in range(0, height, 128):
            rows = min(128, height - row_start)
            window_transform = transform * Affine.translation(0, row_start)
            inside_2d = geometry_mask(
                [mapping(projected_hull)],
                out_shape=(rows, width),
                transform=window_transform,
                invert=True,
                all_touched=False,
            )
            rr, cc = np.nonzero(inside_2d)
            block = np.full((rows, width), nodata, dtype=np.float32)
            if len(rr):
                xx = transform.c + (cc + 0.5) * transform.a
                yy = transform.f + (rr + row_start + 0.5) * transform.e
                coords_inside = np.column_stack([xx, yy])
                if np.allclose(values, 0.0):
                    block[rr, cc] = 0.0
                else:
                    distances, indices = tree.query(coords_inside, k=min(4, len(values)))
                    if distances.ndim == 1:
                        distances = distances[:, None]
                        indices = indices[:, None]
                    exact = distances[:, 0] < 1e-6
                    interpolated = np.empty(len(distances), dtype=np.float32)
                    interpolated[exact] = values[indices[exact, 0]]
                    nonexact = ~exact
                    if nonexact.any():
                        weights = 1.0 / np.maximum(distances[nonexact], 1e-6) ** 2
                        interpolated[nonexact] = (
                            (weights * values[indices[nonexact]]).sum(axis=1)
                            / weights.sum(axis=1)
                        )
                    block[rr, cc] = interpolated
            dst.write(block, 1, window=((row_start, row_start + rows), (0, width)))
            mask = (block != nodata).astype(np.uint8) * 255
            dst.write_mask(mask, window=((row_start, row_start + rows), (0, width)))
        dst.set_band_description(1, "IDW-interpolated probability-weighted expected rainfall (mm/hr)")
        dst.update_tags(
            spatial_representation="interpolated_grid",
            interpolation="inverse_distance_weighting_power_2_k_4",
            support="convex_hull_of_nine_forecast_points",
            native_weather_resolution="not_available",
        )


def main(evidence_dir=EVIDENCE, output_dir=OUT, source_snapshot_status="HISTORICAL_REPLAY_NOT_LIVE"):
    evidence_dir = Path(evidence_dir)
    output_dir = Path(output_dir)
    manifest_path = evidence_dir / "forecast_evidence_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    retrieved_at = parse_dt(manifest["retrieved_at"])
    output_dir.mkdir(parents=True, exist_ok=True)
    requests = []
    input_records = {}

    for horizon_label, (horizon_enum, filename) in HORIZONS.items():
        source_path = evidence_dir / filename
        points, rainfall_values, probability_values, expected_values, valid_time = read_source(source_path)
        if valid_time <= retrieved_at:
            raise ValueError(f"{filename}: valid time is not after retrieval time.")
        raster_path = output_dir / f"rainfall_interpolated_{horizon_label}.tif"
        # Use the actual source retrieval time as issue_time. The engine records
        # actual lead time and warns if it differs from the filename's nominal horizon.
        hull = MultiPoint(points).convex_hull
        make_interpolated_raster(raster_path, points, expected_values, hull)

        raster_meta = RasterMetadata(
            crs=GCC_REFERENCE_GRID.crs,
            width=GCC_REFERENCE_GRID.width,
            height=GCC_REFERENCE_GRID.height,
            transform=GCC_REFERENCE_GRID.transform,
            resolution_x=GCC_REFERENCE_GRID.resolution_x,
            resolution_y=GCC_REFERENCE_GRID.resolution_y,
            nodata=GCC_REFERENCE_GRID.nodata,
        )
        rainfall = RainfallEvidence(
            raster_path=str(raster_path),
            source_id="Open-Meteo probability-weighted expected precipitation; IDW interpolation of nine forecast points",
            units="mm/hr",
            temporal_semantics="instantaneous_rate",
            issue_time=retrieved_at,
            valid_time=valid_time,
            metadata=raster_meta,
            is_forecast=True,
            spatial_representation=SpatialRepresentation.INTERPOLATED_GRID,
            native_resolution_description="Nine source point samples; no native cell boundaries/resolution supplied",
        )
        requests.append(PredictionRequest(
            issue_time=retrieved_at,
            horizon=horizon_enum,
            rainfall=rainfall,
            geographic_context={
                "interpolation_method": "IDW power=2, up to 4 nearest points",
                "source_point_count": len(points),
                "source_forecast_file": str(source_path),
                "source_retrieved_at": retrieved_at.isoformat(),
                "source_valid_time": valid_time.isoformat(),
                "support": "convex hull of nine source points only",
            },
        ))
        input_records[horizon_label] = {
            "source_file": str(source_path),
            "raster_file": str(raster_path),
            "valid_time": valid_time.isoformat(),
            "actual_lead_hours": round((valid_time - retrieved_at).total_seconds() / 3600, 6),
            "source_points": len(points),
            "rainfall_min_mm": float(rainfall_values.min()),
            "rainfall_max_mm": float(rainfall_values.max()),
            "rainfall_probability_min_percent": float(np.nanmin(probability_values)) if np.isfinite(probability_values).any() else None,
            "rainfall_probability_max_percent": float(np.nanmax(probability_values)) if np.isfinite(probability_values).any() else None,
            "expected_rainfall_min_mm": float(expected_values.min()),
            "expected_rainfall_max_mm": float(expected_values.max()),
            "all_zero": bool(np.allclose(expected_values, 0)),
            "risk_input_definition": "forecast precipitation amount × forecast precipitation probability / 100",
        }

    results = run_all_horizons(requests, output_dir / "predictions")
    summary = {
        "product": "ResQTwin experimental horizon-specific rainfall risk scenarios",
        "study_area": "Greater Chennai Corporation",
        "source_retrieved_at": retrieved_at.isoformat(),
        "source_snapshot_status": source_snapshot_status,
        "spatial_method": "IDW interpolation inside convex hull of nine forecast points",
        "important": "Interpolated output is not native 10 m weather data and is not a calibrated flood prediction.",
        "horizons": {},
    }

    for label, result in results.items():
        if source_snapshot_status == "LIVE_OPEN_METEO_RETRIEVAL" and result.metadata_path:
            metadata_path = Path(result.metadata_path)
            run_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            run_metadata["source_snapshot_status"] = source_snapshot_status
            run_metadata["limitations"] = [
                limitation for limitation in run_metadata.get("limitations", [])
                if limitation != "Forecast snapshot is historical and not an operational current forecast."
            ]
            run_metadata["limitations"].append(
                "Weather forecast evidence was retrieved during this assessment; the rainfall index remains experimental and is not independently validated."
            )
            metadata_path.write_text(json.dumps(run_metadata, indent=2), encoding="utf-8")
        record = {
            "status": result.status.value,
            "reason": result.reason,
            "warnings": list(result.warnings),
            "risk_score_raster": result.risk_score_path,
            "risk_category_raster": result.risk_category_path,
            "uncertainty_raster": result.uncertainty_path,
            "data_quality_raster": result.data_quality_path,
            "metadata": result.metadata_path,
            "source": input_records[label],
        }
        if result.risk_category_path:
            geojson_path = output_dir / "predictions" / label / f"gcc_flood_risk_{label}_risk_category.geojson"
            export_info = export_risk_geojson(
                result.risk_category_path, geojson_path,
                metadata={
                    "forecast_horizon": label,
                    "source_valid_time": input_records[label]["valid_time"],
                    "interpretation": "Experimental rainfall-risk index; not flood probability.",
                    "source_point_count": 9,
                    "spatial_representation": "interpolated_grid",
                },
            )
            record["risk_category_geojson"] = export_info["path"]
            record["geojson_feature_count"] = export_info["feature_count"]
        summary["horizons"][label] = record

    summary_path = output_dir / "spatial_prediction_run_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"\nSUMMARY: {summary_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", type=Path, default=EVIDENCE)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--source-snapshot-status", default="HISTORICAL_REPLAY_NOT_LIVE")
    args = parser.parse_args()
    main(args.evidence_dir, args.output_dir, args.source_snapshot_status)
