from __future__ import annotations

import math
import threading
import os
import pickle
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
import rasterio
from pyproj import Transformer
from shapely.ops import transform as transform_geometry

from app.services.geospatial_service import (
    get_geospatial_data,
    AI_FLOOD_GRAPH_STATE_PATH,
)


# Parameters taken from the existing Shivanshu flood-routing scripts.
SAMPLE_SPACING_M = 10.0
RISK_THRESHOLD = 0.10
BLOCK_FLOOD_FRACTION = 0.50
BASE_FLOOD_PENALTY = 2.0
PROBABILITY_WEIGHT = 0.50

# The current U-Net inference does not produce the categorical uncertainty
# raster used by Shivanshu's advanced script. Therefore use neutral u=1.0.
UNCERTAINTY_MULTIPLIER = 1.0

_UPDATE_LOCK = threading.Lock()


def _validate_rasters(mask_src, probability_src):
    if mask_src.crs is None or probability_src.crs is None:
        raise ValueError("Flood mask and probability raster must both have a CRS.")

    if (
        mask_src.crs != probability_src.crs
        or mask_src.width != probability_src.width
        or mask_src.height != probability_src.height
        or mask_src.transform != probability_src.transform
    ):
        raise ValueError(
            "Flood mask and probability raster grids do not match "
            "(CRS, dimensions or affine transform differ)."
        )

    if mask_src.count < 1 or probability_src.count < 1:
        raise ValueError("Flood rasters must contain at least one band.")


def _sample_edge(geometry, transformer, inverse_transform,
                 mask_array, probability_array,
                 mask_valid_array, probability_valid_array):
    """Sample a WGS84 road geometry against the aligned projected rasters."""
    if geometry is None or geometry.is_empty:
        return None

    projected = transform_geometry(transformer.transform, geometry)
    if projected.is_empty or projected.length < 0:
        return None

    length = float(projected.length)
    count = max(2, int(math.ceil(length / SAMPLE_SPACING_M)) + 1)
    distances = np.linspace(0.0, length, count, dtype=np.float64)
    points = [projected.interpolate(float(distance)) for distance in distances]

    xs = np.fromiter((point.x for point in points), dtype=np.float64, count=count)
    ys = np.fromiter((point.y for point in points), dtype=np.float64, count=count)

    cols_f, rows_f = inverse_transform * (xs, ys)
    cols = np.floor(cols_f).astype(np.int64)
    rows = np.floor(rows_f).astype(np.int64)

    height, width = mask_array.shape
    inside = (
        (rows >= 0) & (rows < height)
        & (cols >= 0) & (cols < width)
    )

    if not inside.any():
        return None

    rows_in = rows[inside]
    cols_in = cols[inside]

    mask_values = mask_array[rows_in, cols_in]
    probability_values = probability_array[rows_in, cols_in]

    valid = (
        mask_valid_array[rows_in, cols_in]
        & probability_valid_array[rows_in, cols_in]
        & np.isfinite(mask_values)
        & np.isfinite(probability_values)
        & (mask_values >= 0)
        & (mask_values <= 1)
        & (probability_values >= 0)
        & (probability_values <= 1)
    )

    valid_count = int(valid.sum())
    total_count = int(count)

    if valid_count == 0:
        return {
            "flood_valid_samples": 0,
            "flood_total_samples": total_count,
            "flood_valid_coverage": 0.0,
            "flood_fraction": None,
            "flood_probability_mean": None,
            "flood_probability_max": None,
            "flood_pct": None,
            "flood_affected": False,
            "flood_blocked": False,
            "flood_status": "UNKNOWN",
            "uncertainty_category": None,
            "uncertainty_status": "NOT_PROVIDED",
            "flood_time_multiplier": None,
            "flood_travel_time_min": None,
        }

    valid_mask = mask_values[valid]
    valid_probability = probability_values[valid]

    fraction = float(np.mean(valid_mask >= 0.5))
    probability_mean = float(np.mean(valid_probability))
    probability_max = float(np.max(valid_probability))

    affected = fraction > 0.0
    blocked = fraction >= BLOCK_FLOOD_FRACTION

    if blocked:
        status = "BLOCKED"
    elif fraction >= RISK_THRESHOLD:
        status = "HIGH_RISK"
    elif affected:
        status = "RISKY"
    else:
        status = "OPEN"

    if affected:
        multiplier = (
            (1.0 + BASE_FLOOD_PENALTY * fraction)
            * (1.0 + PROBABILITY_WEIGHT * probability_mean)
            * UNCERTAINTY_MULTIPLIER
        )
    else:
        multiplier = 1.0

    return {
        "flood_valid_samples": valid_count,
        "flood_total_samples": total_count,
        "flood_valid_coverage": valid_count / total_count,
        "flood_fraction": fraction,
        "flood_probability_mean": probability_mean,
        "flood_probability_max": probability_max,
        "flood_pct": fraction * 100.0,
        "flood_affected": affected,
        "flood_blocked": blocked,
        "flood_status": status,
        "uncertainty_category": None,
        "uncertainty_status": "NOT_PROVIDED",
        "flood_time_multiplier": multiplier,
        "flood_travel_time_min": None,  # filled using the base edge time below
    }


def update_ai_flood_graph(
    mask_path: str | Path,
    probability_path: str | Path,
    run_id: str | None = None,
    inference_timestamp: str | None = None,
) -> dict:
    """
    Recalculate flood attributes on the existing AI flood MultiDiGraph.

    The current graph's directed topology, node IDs, parallel edges and
    geometries are retained. The active graph is swapped only after all
    raster sampling succeeds.
    """
    mask_path = Path(mask_path)
    probability_path = Path(probability_path)

    if not mask_path.is_file() or not probability_path.is_file():
        raise FileNotFoundError("Required flood mask/probability raster is missing.")

    with _UPDATE_LOCK:
        data = get_geospatial_data()
        old_graph = data.ai_flood_graph

        if not isinstance(old_graph, nx.MultiDiGraph):
            raise TypeError("The AI flood routing graph must be a MultiDiGraph.")

        # Read the two small, aligned outputs once; avoid thousands of
        # repeated rasterio.sample calls across the 213k directed arcs.
        with rasterio.open(mask_path) as mask_src, rasterio.open(
            probability_path
        ) as probability_src:
            _validate_rasters(mask_src, probability_src)

            mask_array = mask_src.read(1)
            probability_array = probability_src.read(1)

            mask_valid_array = mask_src.read_masks(1) > 0
            probability_valid_array = probability_src.read_masks(1) > 0

            if mask_src.nodata is not None:
                mask_valid_array &= mask_array != mask_src.nodata
            if probability_src.nodata is not None:
                probability_valid_array &= probability_array != probability_src.nodata

            transformer = Transformer.from_crs(
                "EPSG:4326", mask_src.crs, always_xy=True
            )
            inverse_transform = ~mask_src.transform

            updates = {}
            status_counts = Counter()
            valid_edge_count = 0

            for source, target, key, attrs in old_graph.edges(
                keys=True, data=True
            ):
                impact = _sample_edge(
                    attrs.get("geometry"),
                    transformer,
                    inverse_transform,
                    mask_array,
                    probability_array,
                    mask_valid_array,
                    probability_valid_array,
                )

                if impact is None:
                    impact = {
                        "flood_valid_samples": 0,
                        "flood_total_samples": 0,
                        "flood_valid_coverage": 0.0,
                        "flood_fraction": None,
                        "flood_probability_mean": None,
                        "flood_probability_max": None,
                        "flood_pct": None,
                        "flood_affected": False,
                        "flood_blocked": False,
                        "flood_status": "UNKNOWN",
                        "uncertainty_category": None,
                        "uncertainty_status": "NOT_PROVIDED",
                        "flood_time_multiplier": None,
                        "flood_travel_time_min": None,
                    }

                base_time = attrs.get("travel_time_min")
                try:
                    base_time = float(base_time)
                except (TypeError, ValueError):
                    base_time = math.nan

                if impact["flood_status"] == "BLOCKED":
                    impact["flood_travel_time_min"] = math.inf
                elif impact["flood_status"] == "UNKNOWN" or not math.isfinite(base_time):
                    impact["flood_travel_time_min"] = math.nan
                else:
                    impact["flood_travel_time_min"] = (
                        base_time * float(impact["flood_time_multiplier"])
                    )

                updates[(source, target, key)] = impact
                status_counts[impact["flood_status"]] += 1
                if impact["flood_valid_samples"] > 0:
                    valid_edge_count += 1

        # Copy graph structure and edge attribute dictionaries. Shapely
        # geometries and other immutable attribute values remain shared.
        updated_graph = old_graph.copy()
        for edge_id, impact in updates.items():
            source, target, key = edge_id
            updated_graph[source][target][key].update(impact)
            updated_graph[source][target][key]["flood_source_run_id"] = run_id
            updated_graph[source][target][key][
                "flood_inference_timestamp"
            ] = inference_timestamp

        updated_graph.graph["flood_source_run_id"] = run_id
        updated_graph.graph["flood_inference_timestamp"] = inference_timestamp
        updated_graph.graph["flood_uncertainty_status"] = "NOT_PROVIDED"
        updated_graph.graph["flood_sampling_spacing_m"] = SAMPLE_SPACING_M

        # Persist the fully updated graph before making it active. The temp
        # file is in the same directory so os.replace is atomic on this disk.
        AI_FLOOD_GRAPH_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = AI_FLOOD_GRAPH_STATE_PATH.with_suffix(
            AI_FLOOD_GRAPH_STATE_PATH.suffix + ".tmp"
        )
        try:
            with temporary_path.open("wb") as file:
                pickle.dump(updated_graph, file, protocol=pickle.HIGHEST_PROTOCOL)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary_path, AI_FLOOD_GRAPH_STATE_PATH)
        except Exception:
            try:
                temporary_path.unlink(missing_ok=True)
            finally:
                raise

        # Atomic pointer replacement: requests already holding the old graph
        # can finish; new requests receive the fully updated graph.
        data.ai_flood_graph = updated_graph

        # Scenario-weighted routes must incorporate this new U-Net road state.
        from app.services.spatial_scenario_service import clear_scenario_routing_graph_cache
        clear_scenario_routing_graph_cache()

        # Snap-node cache is based on edges with usable flood weights.
        from app.services.routing_service import _get_metric_nodes
        _get_metric_nodes.cache_clear()

        return {
            "status": "success",
            "run_id": run_id,
            "inference_timestamp": inference_timestamp,
            "directed_edges_updated": len(updates),
            "edges_with_valid_raster_samples": valid_edge_count,
            "status_counts": dict(status_counts),
            "sampling_spacing_m": SAMPLE_SPACING_M,
            "uncertainty": "Not supplied by current inference; neutral multiplier 1.0 used.",
            "graph_persisted_to_disk": True,
            "graph_state_path": str(AI_FLOOD_GRAPH_STATE_PATH),
            "note": (
                "Updated and persisted the AI flood graph. The original GeoJSON "
                "source graph was not overwritten."
            ),
        }
