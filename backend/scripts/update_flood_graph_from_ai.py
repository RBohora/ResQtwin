
import math
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from shapely.geometry import LineString, MultiLineString

BACKEND_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_ROOT))

from app.core.config import FLOOD_DIRECTED_EDGES_PATH


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

AI_RUN_ID = "17f1f0b8d14b4f60ad5e5e1337c7e82b"

AI_OUTPUT_DIR = (
    BACKEND_ROOT / "data" / "ai_outputs" / AI_RUN_ID
)

FLOOD_MASK_PATH = AI_OUTPUT_DIR / "flood_mask.tif"
FLOOD_PROBABILITY_PATH = AI_OUTPUT_DIR / "flood_probability.tif"

OUTPUT_DIR = BACKEND_ROOT / "data" / "geospatial_outputs"
OUTPUT_PATH = OUTPUT_DIR / "flood_directed_edges_ai.geojson"

PROBABILITY_THRESHOLD = 0.80

SAMPLE_SPACING_M = 10.0
MIN_VALID_COVERAGE = 0.50

RISK_THRESHOLD = 0.10
BLOCK_THRESHOLD = 0.50

RISK_TIME_MULTIPLIER = 1.5
HIGH_RISK_TIME_MULTIPLIER = 3.0


# ---------------------------------------------------------
# GEOMETRY SAMPLING
# ---------------------------------------------------------

def sample_points(geometry, spacing_m):
    if geometry is None or geometry.is_empty:
        return []

    if isinstance(geometry, MultiLineString):
        geometry = LineString(
            [coordinate for line in geometry.geoms
             for coordinate in line.coords]
        )

    if not isinstance(geometry, LineString):
        raise ValueError(
            f"Unsupported road geometry: {geometry.geom_type}"
        )

    length = geometry.length

    if length <= 0:
        return [geometry.interpolate(0)]

    count = max(2, math.ceil(length / spacing_m) + 1)

    return [
        geometry.interpolate(distance)
        for distance in np.linspace(0, length, count)
    ]


def sample_values(source, points):
    coordinates = [(point.x, point.y) for point in points]

    return list(source.sample(coordinates, masked=True))


# ---------------------------------------------------------
# ROAD IMPACT
# ---------------------------------------------------------

def classify_road(flood_fraction):
    if flood_fraction >= BLOCK_THRESHOLD:
        return "BLOCKED"

    if flood_fraction >= RISK_THRESHOLD:
        return "HIGH_RISK"

    if flood_fraction > 0:
        return "RISKY"

    return "OPEN"


def adjusted_travel_time(base_time, status):
    if status == "UNKNOWN" or status == "BLOCKED":
        return None

    if status == "RISKY":
        return base_time * RISK_TIME_MULTIPLIER

    if status == "HIGH_RISK":
        return base_time * HIGH_RISK_TIME_MULTIPLIER

    return base_time


def analyse_edge(geometry, mask_src, probability_src):
    points = sample_points(geometry, SAMPLE_SPACING_M)

    if not points:
        return {
            "flood_status": "UNKNOWN",
            "flood_fraction": None,
            "flood_probability_mean": None,
            "flood_probability_max": None,
            "flood_valid_samples": 0,
            "flood_total_samples": 0,
            "flood_valid_coverage": 0.0,
            "flood_blocked": False,
            "flood_affected": None,
            "flood_travel_time_min": None,
        }

    mask_values = sample_values(mask_src, points)
    probability_values = sample_values(probability_src, points)

    flooded_samples = []
    valid_probabilities = []

    for mask_value, probability_value in zip(
        mask_values, probability_values
    ):
        if (
            np.ma.is_masked(mask_value)
            or np.ma.is_masked(probability_value)
        ):
            continue

        mask_value = float(mask_value)
        probability_value = float(probability_value)

        if not (
            math.isfinite(mask_value)
            and math.isfinite(probability_value)
        ):
            continue

        if not 0.0 <= probability_value <= 1.0:
            continue

        valid_probabilities.append(probability_value)

        # The binary mask and documented model-score threshold
        # must both identify a flooded sample.
        flooded_samples.append(
            mask_value >= 1
            and probability_value >= PROBABILITY_THRESHOLD
        )

    total_samples = len(points)
    valid_samples = len(valid_probabilities)

    coverage = valid_samples / total_samples

    if (
        valid_samples == 0
        or coverage < MIN_VALID_COVERAGE
    ):
        return {
            "flood_status": "UNKNOWN",
            "flood_fraction": None,
            "flood_probability_mean": (
                float(np.mean(valid_probabilities))
                if valid_probabilities else None
            ),
            "flood_probability_max": (
                float(np.max(valid_probabilities))
                if valid_probabilities else None
            ),
            "flood_valid_samples": valid_samples,
            "flood_total_samples": total_samples,
            "flood_valid_coverage": round(coverage, 4),
            "flood_blocked": False,
            "flood_affected": None,
            "flood_travel_time_min": None,
        }

    flood_fraction = float(np.mean(flooded_samples))
    status = classify_road(flood_fraction)

    return {
        "flood_status": status,
        "flood_fraction": flood_fraction,
        "flood_probability_mean": float(
            np.mean(valid_probabilities)
        ),
        "flood_probability_max": float(
            np.max(valid_probabilities)
        ),
        "flood_valid_samples": valid_samples,
        "flood_total_samples": total_samples,
        "flood_valid_coverage": round(coverage, 4),
        "flood_blocked": status == "BLOCKED",
        "flood_affected": flood_fraction > 0,
        "flood_travel_time_min": None,
    }


# ---------------------------------------------------------
# MAIN PROCESS
# ---------------------------------------------------------

def main():
    print("RESQTWIN AI-TO-ROAD FLOOD INTEGRATION")
    print("=" * 55)

    for path in (
        FLOOD_DIRECTED_EDGES_PATH,
        FLOOD_MASK_PATH,
        FLOOD_PROBABILITY_PATH,
    ):
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    print("\nLoading directed flood graph...")
    edges = gpd.read_file(FLOOD_DIRECTED_EDGES_PATH)

    required = {
        "edge_id",
        "from_node",
        "to_node",
        "travel_time_min",
        "geometry",
    }

    missing = required.difference(edges.columns)

    if missing:
        raise ValueError(f"Missing road columns: {sorted(missing)}")

    if edges.crs is None:
        raise ValueError("Road graph has no CRS.")

    if edges.geometry.isna().any() or edges.geometry.is_empty.any():
        raise ValueError("Road graph contains empty geometries.")

    print("Directed road edges:", f"{len(edges):,}")
    print("Road CRS:", edges.crs)

    print("\nOpening AI flood rasters...")

    with (
        rasterio.open(FLOOD_MASK_PATH) as mask_src,
        rasterio.open(FLOOD_PROBABILITY_PATH) as probability_src,
    ):
        if mask_src.crs is None or probability_src.crs is None:
            raise ValueError("An AI raster has no CRS.")

        if (
            mask_src.crs != probability_src.crs
            or mask_src.transform != probability_src.transform
            or mask_src.width != probability_src.width
            or mask_src.height != probability_src.height
        ):
            raise ValueError(
                "Mask and probability rasters are not on the same grid."
            )

        if not mask_src.crs.is_projected:
            raise ValueError(
                "Expected a projected AI raster CRS for metre-based sampling."
            )

        print("Raster CRS:", mask_src.crs)
        print("Raster dimensions:", mask_src.width, "x", mask_src.height)
        print("Probability threshold:", PROBABILITY_THRESHOLD)

        roads_raster_crs = edges.to_crs(mask_src.crs)

        results = []

        total = len(edges)

        print("\nSampling AI rasters along directed roads...")

        for index, geometry in enumerate(
            roads_raster_crs.geometry
        ):
            if index % 10000 == 0:
                print(f"Processed {index:,} / {total:,} roads")

            results.append(
                analyse_edge(
                    geometry,
                    mask_src,
                    probability_src,
                )
            )

    impact = gpd.GeoDataFrame(
        results,
        geometry=edges.geometry,
        crs=edges.crs,
    )

    # Preserve all original directed edge attributes and geometry.
    for column in impact.columns:
        if column != "geometry":
            edges[column] = impact[column].values

    edges["flood_pct"] = (
        edges["flood_fraction"] * 100.0
    )

    edges["flood_time_multiplier"] = np.select(
        [
            edges["flood_status"] == "RISKY",
            edges["flood_status"] == "HIGH_RISK",
        ],
        [
            RISK_TIME_MULTIPLIER,
            HIGH_RISK_TIME_MULTIPLIER,
        ],
        default=1.0,
    )

    edges["flood_travel_time_min"] = [
        adjusted_travel_time(float(base), status)
        for base, status in zip(
            edges["travel_time_min"],
            edges["flood_status"],
        )
    ]

    # Unknown and blocked edges must not be used by flood routing.
    edges["routing_weight"] = edges["flood_travel_time_min"]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\nSaving new AI-derived directed graph...")
    edges.to_file(OUTPUT_PATH, driver="GeoJSON")

    print("\nFLOOD IMPACT SUMMARY")
    print("=" * 55)

    print("Total directed edges:", f"{len(edges):,}")

    for status in ("OPEN", "RISKY", "HIGH_RISK", "BLOCKED", "UNKNOWN"):
        count = int((edges["flood_status"] == status).sum())
        print(f"{status}: {count:,}")

    print(
        "Mean valid raster coverage:",
        round(float(edges["flood_valid_coverage"].mean()), 4),
    )

    print("\nOutput:", OUTPUT_PATH)
    print("\nAI-to-road processing completed.")
    print("Original source graph and PostGIS tables were not modified.")


if __name__ == "__main__":
    main()
