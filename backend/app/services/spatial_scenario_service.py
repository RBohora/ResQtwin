from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import networkx as nx
import numpy as np
import rasterio
from pyproj import Transformer
from shapely.ops import transform as transform_geometry

from app.services.geospatial_service import get_geospatial_data


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SCENARIO_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "chennai"
    / "spatial_prediction_scenarios_v1"
)
EVIDENCE_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "chennai"
    / "open_meteo_forecast_evidence_v1"
)
HORIZONS = ("1h", "3h", "6h")
SCENARIO_SAMPLE_SPACING_M = 50.0

_GRAPH_CACHE: dict[str, nx.MultiDiGraph] = {}
_GRAPH_CACHE_LOCK = threading.RLock()

RASTER_NAMES = {
    "risk_score": "gcc_flood_risk_{horizon}_risk_score.tif",
    "risk_category": "gcc_flood_risk_{horizon}_risk_category.tif",
    "uncertainty": "gcc_flood_risk_{horizon}_uncertainty.tif",
    "data_quality": "gcc_flood_risk_{horizon}_data_quality.tif",
}


def clear_scenario_routing_graph_cache() -> None:
    """Drop cached weighted graphs after either source raster changes."""
    with _GRAPH_CACHE_LOCK:
        _GRAPH_CACHE.clear()


def validate_horizon(horizon: str) -> str:
    value = str(horizon).lower()
    if value not in HORIZONS:
        raise ValueError("Forecast horizon must be one of: 1h, 3h, 6h.")
    return value


def _active_scenario_root() -> tuple[Path, str | None, dict]:
    pointer_path = SCENARIO_ROOT / "current_live_run.json"
    if pointer_path.is_file():
        pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
        relative_dir = Path(str(pointer.get("relative_dir", "")))
        root = (SCENARIO_ROOT / relative_dir).resolve()
        scenario_root = SCENARIO_ROOT.resolve()
        if root.is_relative_to(scenario_root) and root.is_dir():
            return root, str(pointer.get("run_id") or ""), pointer
    return SCENARIO_ROOT, None, {}


def horizon_directory(horizon: str) -> Path:
    active_root, _run_id, _pointer = _active_scenario_root()
    return active_root / "predictions" / validate_horizon(horizon)


def horizon_metadata(horizon: str) -> dict:
    horizon = validate_horizon(horizon)
    path = horizon_directory(horizon) / RASTER_NAMES["risk_score"].format(horizon=horizon)
    metadata_path = path.with_name(
        f"gcc_flood_risk_{horizon}_metadata.json"
    )
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Scenario metadata not found for {horizon}.")
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def scenario_raster_path(horizon: str, layer: str) -> Path:
    horizon = validate_horizon(horizon)
    if layer not in RASTER_NAMES:
        raise ValueError("Unknown spatial scenario layer.")
    path = (horizon_directory(horizon) / RASTER_NAMES[layer].format(horizon=horizon)).resolve()
    root = SCENARIO_ROOT.resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise FileNotFoundError(f"{layer} raster is unavailable for {horizon}.")
    return path


def latest_scenario_manifest() -> dict:
    active_root, run_id, pointer = _active_scenario_root()
    summary_path = active_root / "spatial_prediction_run_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError("No packaged spatial prediction run was found.")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    horizons = {}
    for horizon in HORIZONS:
        metadata = horizon_metadata(horizon)
        source_evidence = (summary.get("horizons", {}).get(horizon, {}).get("source") or {})
        score_path = scenario_raster_path(horizon, "risk_score")
        with rasterio.open(score_path) as src:
            if src.crs is None:
                raise ValueError(f"The {horizon} rainfall scenario has no CRS.")
            from rasterio.warp import transform_bounds

            west, south, east, north = transform_bounds(
                src.crs, "EPSG:4326", *src.bounds, densify_pts=21
            )
            grid = {
                "crs": src.crs.to_string(),
                "width": src.width,
                "height": src.height,
                "resolution_x": abs(float(src.transform.a)),
                "resolution_y": abs(float(src.transform.e)),
            }
        source_valid_time = metadata.get("source_valid_time")
        horizons[horizon] = {
            "status": metadata.get("status_interpretation", "CONDITIONAL_EXPERIMENTAL_SCENARIO"),
            "issue_time": metadata.get("issue_or_retrieval_time"),
            "valid_time": source_valid_time,
            "actual_lead_hours": metadata.get("actual_lead_hours_from_retrieval"),
            "nominal_horizon_hours": metadata.get("nominal_horizon_hours"),
            "spatial_representation": metadata.get("spatial_representation"),
            "source_point_count": metadata.get("source_point_count"),
            "rainfall_min_mm_hr": metadata.get("rainfall_min_mm_hr"),
            "rainfall_max_mm_hr": metadata.get("rainfall_max_mm_hr"),
            "forecast_evidence": {
                "rainfall_min_mm": source_evidence.get("rainfall_min_mm"),
                "rainfall_max_mm": source_evidence.get("rainfall_max_mm"),
                "probability_min_percent": source_evidence.get("rainfall_probability_min_percent"),
                "probability_max_percent": source_evidence.get("rainfall_probability_max_percent"),
                "expected_rainfall_min_mm": source_evidence.get("expected_rainfall_min_mm"),
                "expected_rainfall_max_mm": source_evidence.get("expected_rainfall_max_mm"),
            },
            "all_valid_rainfall_zero": metadata.get("all_valid_rainfall_zero"),
            "valid_pixel_fraction": metadata.get("valid_pixel_fraction"),
            "category_thresholds": metadata.get("category_thresholds", {}),
            "warnings": metadata.get("warnings", []),
            "limitations": metadata.get("limitations", []),
            "bounds": [[south, west], [north, east]],
            "grid": grid,
            "layers": {
                layer: f"/api/v1/flood-intelligence/spatial-scenarios/{horizon}/{layer}.png?run={run_id or 'packaged'}"
                for layer in RASTER_NAMES
            },
            "scenario_run_id": run_id or "packaged-handoff",
            "source_snapshot_status": summary.get("source_snapshot_status", "UNKNOWN"),
            "risk_category_geojson": str(
                (horizon_directory(horizon) / f"gcc_flood_risk_{horizon}_risk_category.geojson").relative_to(PROJECT_ROOT)
            ).replace("\\", "/"),
        }

    return {
        "status": "available",
        "product": summary.get("product"),
        "study_area": summary.get("study_area"),
        "source_snapshot_status": summary.get("source_snapshot_status", "UNKNOWN"),
        "retrieved_at": summary.get("source_retrieved_at"),
        "run_id": run_id or "packaged-handoff",
        "provider": "Open-Meteo",
        "experimental": True,
        "interpretation": (
            "Rainfall-driven experimental scenario index. It is not a calibrated "
            "flood probability, observed inundation layer, flood depth, or official warning."
        ),
        "route_cost_rule": (
            "Latest Sentinel-1 U-Net road evidence is retained when available; "
            "the rainfall scenario adds a separate experimental cost adjustment."
        ),
        "horizons": horizons,
        "warnings": summary.get("important"),
    }


def _safe_weight(value) -> float | None:
    try:
        weight = float(value)
    except (TypeError, ValueError):
        return None
    return weight if math.isfinite(weight) and weight >= 0 else None


def _sample_risk_on_edge(geometry, transformer, inverse_transform, score, category, valid):
    if geometry is None or geometry.is_empty:
        return None
    projected = transform_geometry(transformer.transform, geometry)
    length = float(projected.length)
    count = max(2, int(math.ceil(length / SCENARIO_SAMPLE_SPACING_M)) + 1)
    distances = np.linspace(0.0, length, count, dtype=np.float64)
    points = [projected.interpolate(float(distance)) for distance in distances]
    xs = np.fromiter((point.x for point in points), dtype=np.float64, count=count)
    ys = np.fromiter((point.y for point in points), dtype=np.float64, count=count)
    cols_f, rows_f = inverse_transform * (xs, ys)
    cols = np.floor(cols_f).astype(np.int64)
    rows = np.floor(rows_f).astype(np.int64)
    inside = (
        (rows >= 0) & (rows < score.shape[0])
        & (cols >= 0) & (cols < score.shape[1])
    )
    if not inside.any():
        return None
    row_values = rows[inside]
    col_values = cols[inside]
    sample_valid = valid[row_values, col_values]
    if not sample_valid.any():
        return None
    score_values = score[row_values[sample_valid], col_values[sample_valid]]
    category_values = category[row_values[sample_valid], col_values[sample_valid]]
    return {
        "sample_count": count,
        "valid_sample_count": int(sample_valid.sum()),
        "coverage": float(sample_valid.sum() / count),
        "mean_score": float(np.mean(score_values)),
        "max_score": float(np.max(score_values)),
        "max_category": int(np.max(category_values)),
    }


def get_scenario_routing_graph(horizon: str) -> tuple[nx.MultiDiGraph, dict]:
    """Return a cached road graph weighted by one experimental rainfall horizon."""
    horizon = validate_horizon(horizon)
    with _GRAPH_CACHE_LOCK:
        if horizon in _GRAPH_CACHE:
            graph = _GRAPH_CACHE[horizon]
            return graph, dict(graph.graph["spatial_scenario_provenance"])

        score_path = scenario_raster_path(horizon, "risk_score")
        category_path = scenario_raster_path(horizon, "risk_category")
        quality_path = scenario_raster_path(horizon, "data_quality")
        metadata = horizon_metadata(horizon)
        geospatial = get_geospatial_data()
        # Reuse the latest raster-sampled Sentinel-1 road state when present.
        # The rainfall scenario then adds an independent cost adjustment.
        ai_graph = geospatial.ai_flood_graph
        has_unet_state = bool(ai_graph.graph.get("flood_source_run_id"))
        base_graph = ai_graph if has_unet_state else geospatial.osm_graph

        with rasterio.open(score_path) as score_src, rasterio.open(category_path) as category_src, rasterio.open(quality_path) as quality_src:
            reference = (score_src.crs, score_src.width, score_src.height, score_src.transform)
            for name, candidate in (("category", category_src), ("data quality", quality_src)):
                if (candidate.crs, candidate.width, candidate.height, candidate.transform) != reference:
                    raise ValueError(f"The {horizon} {name} raster is not aligned to the risk-score grid.")
            if score_src.crs is None:
                raise ValueError("The rainfall scenario raster has no CRS.")
            score = score_src.read(1).astype(np.float32)
            category = category_src.read(1).astype(np.uint8)
            quality = quality_src.read(1)
            valid = (
                (score_src.read_masks(1) > 0)
                & (category_src.read_masks(1) > 0)
                & (quality_src.read_masks(1) > 0)
                & (quality == 1)
                & np.isfinite(score)
                & (score >= 0)
                & (score <= 100)
                & np.isin(category, [1, 2, 3, 4])
            )
            if not valid.any():
                raise ValueError(f"No valid rainfall scenario pixels are available for {horizon}.")

            transformer = Transformer.from_crs("EPSG:4326", score_src.crs, always_xy=True)
            inverse_transform = ~score_src.transform
            weighted_graph = base_graph.copy()
            status_counts: dict[str, int] = {}
            edges_with_coverage = 0

            for source, target, key, attrs in weighted_graph.edges(keys=True, data=True):
                impact = _sample_risk_on_edge(
                    attrs.get("geometry"), transformer, inverse_transform,
                    score, category, valid,
                )
                base_time = _safe_weight(attrs.get("travel_time_min"))
                unet_status = str(attrs.get("flood_status", "")).upper()
                unet_blocked = (
                    unet_status == "BLOCKED"
                    or str(attrs.get("flood_blocked", "")).lower() in {"true", "1", "yes"}
                )
                unet_multiplier = _safe_weight(attrs.get("flood_time_multiplier"))
                if unet_multiplier is None or unet_multiplier < 1.0:
                    unet_multiplier = 1.0

                if base_time is None:
                    weighted = math.nan
                    status = "BASE_TIME_UNKNOWN"
                    multiplier = 1.0
                    impact_values = None
                elif unet_blocked:
                    # Keep the U-Net block authoritative; rain cannot reopen it.
                    weighted = math.inf
                    status = "U_NET_BLOCKED"
                    multiplier = 1.0
                    impact_values = None
                elif impact is None:
                    multiplier = unet_multiplier
                    weighted = base_time * multiplier
                    status = "UNKNOWN_COVERAGE"
                    impact_values = None
                else:
                    rain_multiplier = 1.0 + min(impact["mean_score"] / 100.0, 1.0)
                    multiplier = unet_multiplier * rain_multiplier
                    weighted = base_time * multiplier
                    max_category = impact["max_category"]
                    status = {
                        1: "LOW_RAINFALL_INDEX",
                        2: "MODERATE_RAINFALL_INDEX",
                        3: "HIGH_RAINFALL_INDEX",
                        4: "VERY_HIGH_RAINFALL_INDEX",
                    }[max_category]
                    edges_with_coverage += 1
                    impact_values = impact

                edge = weighted_graph[source][target][key]
                edge["flood_travel_time_min"] = weighted
                edge["flood_time_multiplier"] = multiplier
                if not has_unet_state or not unet_blocked:
                    edge["flood_status"] = status
                    edge["flood_blocked"] = False
                edge["unet_flood_status"] = unet_status if has_unet_state else "NO_U_NET_GRAPH_STATE"
                edge["unet_flood_time_multiplier"] = unet_multiplier
                edge["scenario_horizon"] = horizon
                edge["scenario_risk_status"] = status
                edge["scenario_mean_risk_score"] = (
                    impact_values["mean_score"] if impact_values else None
                )
                edge["scenario_max_risk_score"] = (
                    impact_values["max_score"] if impact_values else None
                )
                edge["scenario_max_risk_category"] = (
                    impact_values["max_category"] if impact_values else None
                )
                edge["scenario_sample_coverage"] = (
                    impact_values["coverage"] if impact_values else 0.0
                )
                edge["scenario_route_cost_multiplier"] = multiplier
                status_counts[status] = status_counts.get(status, 0) + 1

        provenance = {
            "source": "ResQTwin packaged spatial rainfall scenario",
            "horizon": horizon,
            "issue_time": metadata.get("issue_or_retrieval_time"),
            "valid_time": metadata.get("source_valid_time"),
            "actual_lead_hours": metadata.get("actual_lead_hours_from_retrieval"),
            "source_point_count": metadata.get("source_point_count"),
            "spatial_representation": metadata.get("spatial_representation"),
            "sample_spacing_m": SCENARIO_SAMPLE_SPACING_M,
            "directed_edges": weighted_graph.number_of_edges(),
            "edges_with_scenario_coverage": edges_with_coverage,
            "edge_status_counts": status_counts,
            "route_cost_rule": "Latest Sentinel-1 U-Net road blocks and penalties are retained when available; experimental rainfall index adds a multiplier. No rainfall-only hard closures are applied.",
            "interpretation": "U-Net mask evidence and experimental rainfall-index route preference are kept distinct; rainfall index is not an observed or calibrated flooded-road layer.",
            "unet_graph_state_available": has_unet_state,
            "unet_source_run_id": ai_graph.graph.get("flood_source_run_id") if has_unet_state else None,
            "all_valid_rainfall_zero": metadata.get("all_valid_rainfall_zero"),
        }
        weighted_graph.graph["spatial_scenario_provenance"] = provenance
        weighted_graph.graph["flood_source_run_id"] = f"spatial-scenario-{horizon}"
        weighted_graph.graph["flood_inference_timestamp"] = metadata.get("issue_or_retrieval_time")
        weighted_graph.graph["flood_sampling_spacing_m"] = SCENARIO_SAMPLE_SPACING_M
        weighted_graph.graph["flood_uncertainty_status"] = "EXPERIMENTAL_RAINFALL_INDEX_NOT_CALIBRATED"
        _GRAPH_CACHE[horizon] = weighted_graph
        return weighted_graph, dict(provenance)


def refresh_live_spatial_scenarios() -> dict:
    """Fetch this run's 1h/3h/6h nine-point weather and generate map rasters.

    Each generated set is versioned and becomes active only after every
    horizon output validates. The bundled handoff remains the fallback.
    """
    project_root = PROJECT_ROOT
    grid_evidence = EVIDENCE_ROOT / "open_meteo_1h_evidence.geojson"
    if not grid_evidence.is_file():
        raise FileNotFoundError("The nine-point Chennai forecast grid is missing.")

    grid_doc = json.loads(grid_evidence.read_text(encoding="utf-8"))
    features = grid_doc.get("features") or []
    if len(features) != 9:
        raise ValueError(f"Expected nine Chennai forecast locations, found {len(features)}.")

    # The model-side weather client is part of Intekhab's delivered source.
    flood_src = project_root / "ai" / "flood_prediction" / "src"
    if str(flood_src) not in sys.path:
        sys.path.insert(0, str(flood_src))
    from weather_client import fetch_weather_inputs  # type: ignore

    issue_time = datetime.now(ZoneInfo("Asia/Kolkata"))
    points = []
    for feature in features:
        longitude, latitude = feature["geometry"]["coordinates"][:2]
        points.append((float(longitude), float(latitude)))

    results: dict[int, dict] = {}
    errors = []
    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = {
            pool.submit(
                fetch_weather_inputs,
                latitude,
                longitude,
                prediction_timestamp=issue_time.isoformat(),
                location_id=f"chennai_grid_{index:02d}",
                timezone_name="Asia/Kolkata",
                timeout=25,
            ): index
            for index, (longitude, latitude) in enumerate(points, start=1)
        }
        for future in as_completed(futures):
            index = futures[future]
            try:
                results[index] = future.result()
            except Exception as exc:
                errors.append(f"point {index}: {type(exc).__name__}: {exc}")
    if errors:
        raise RuntimeError("Spatial forecast retrieval failed: " + "; ".join(errors))

    def parsed_time(value):
        result = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if result.tzinfo is None:
            result = result.replace(tzinfo=ZoneInfo("Asia/Kolkata"))
        return result.astimezone(ZoneInfo("Asia/Kolkata"))

    forecast_indexes = []
    for index in range(1, len(points) + 1):
        by_time = {}
        for record in results[index].get("forecast", []):
            timestamp = parsed_time(record.get("timestamp"))
            precipitation = record.get("precipitation_mm")
            if precipitation is None:
                continue
            by_time[timestamp] = record
        forecast_indexes.append(by_time)

    common_times = set(forecast_indexes[0])
    for by_time in forecast_indexes[1:]:
        common_times.intersection_update(by_time)
    if not common_times:
        raise RuntimeError("No common valid hourly forecast time was returned for all nine locations.")

    run_id = f"{issue_time.strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:8]}"
    run_root = SCENARIO_ROOT / "runs" / run_id
    evidence_dir = run_root / "forecast_evidence"
    evidence_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        "provider": "Open-Meteo",
        "retrieved_at": issue_time.isoformat(),
        "location_count": len(points),
        "locations": [
            {
                "location_id": f"chennai_grid_{index:02d}",
                "coordinates": {"longitude": lon, "latitude": lat},
                "weather_metadata": results[index].get("metadata", {}),
            }
            for index, (lon, lat) in enumerate(points, start=1)
        ],
    }
    (evidence_dir / "forecast_evidence_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    horizon_values = {"1h": 1, "3h": 3, "6h": 6}
    for horizon, hours in horizon_values.items():
        target = issue_time + timedelta(hours=hours)
        valid_time = min(common_times, key=lambda candidate: abs((candidate - target).total_seconds()))
        if abs((valid_time - target).total_seconds()) > 60 * 60:
            raise RuntimeError(f"No hourly forecast aligns closely enough with the {horizon} horizon.")
        output_features = []
        for index, (longitude, latitude) in enumerate(points, start=1):
            record = forecast_indexes[index - 1][valid_time]
            output_features.append({
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [longitude, latitude]},
                "properties": {
                    "provider": "Open-Meteo",
                    "forecast_horizon": f"+{hours}h",
                    "valid_time": valid_time.isoformat(),
                    "precipitation_mm": float(record["precipitation_mm"]),
                    "precipitation_probability_percent": record.get("precipitation_probability_percent"),
                    "risk_assessment_status": "NOT_ASSESSED",
                },
            })
        evidence_doc = {
            "type": "FeatureCollection",
            "name": f"Open-Meteo live +{hours}h forecast evidence",
            "features": output_features,
        }
        filename = f"open_meteo_{horizon}_evidence.geojson"
        (evidence_dir / filename).write_text(json.dumps(evidence_doc, indent=2), encoding="utf-8")

    runner = project_root / "ai" / "flood_prediction" / "run_spatial_predictions.py"
    command = [
        sys.executable,
        str(runner),
        "--evidence-dir", str(evidence_dir),
        "--output-dir", str(run_root),
        "--source-snapshot-status", "LIVE_OPEN_METEO_RETRIEVAL",
    ]
    environment = os.environ.copy()
    existing_pythonpath = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = (
        str(project_root)
        if not existing_pythonpath
        else str(project_root) + os.pathsep + existing_pythonpath
    )
    completed = subprocess.run(
        command,
        cwd=str(project_root),
        env=environment,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "Spatial forecast maps could not be generated. "
            + (completed.stderr or completed.stdout)[-3000:]
        )

    summary_path = run_root / "spatial_prediction_run_summary.json"
    if not summary_path.is_file():
        raise RuntimeError("Spatial prediction runner finished without a summary file.")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    for horizon in HORIZONS:
        metadata = summary.get("horizons", {}).get(horizon, {})
        for key in ("risk_score_raster", "risk_category_raster", "uncertainty_raster", "data_quality_raster"):
            output_path = Path(metadata.get(key) or "")
            if not output_path.is_file():
                raise RuntimeError(f"Generated {horizon} scenario is missing {key}.")

    pointer = {
        "run_id": run_id,
        "relative_dir": str(run_root.relative_to(SCENARIO_ROOT)).replace("\\", "/"),
        "retrieved_at": issue_time.isoformat(),
    }
    pointer_path = SCENARIO_ROOT / "current_live_run.json"
    temporary_path = pointer_path.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(pointer, indent=2), encoding="utf-8")
    os.replace(temporary_path, pointer_path)

    clear_scenario_routing_graph_cache()
    try:
        from app.services.routing_service import _get_metric_nodes
        _get_metric_nodes.cache_clear()
    except Exception:
        pass

    return {
        "status": "available",
        "run_id": run_id,
        "retrieved_at": issue_time.isoformat(),
        "provider": "Open-Meteo",
        "location_count": len(points),
        "horizons": {
            horizon: {
                "valid_time": summary["horizons"][horizon]["source"]["valid_time"],
                "actual_lead_hours": summary["horizons"][horizon]["source"]["actual_lead_hours"],
                "rainfall_min_mm_hr": summary["horizons"][horizon]["source"]["rainfall_min_mm"],
                "rainfall_max_mm_hr": summary["horizons"][horizon]["source"]["rainfall_max_mm"],
                "all_valid_rainfall_zero": summary["horizons"][horizon]["source"]["all_zero"],
            }
            for horizon in HORIZONS
        },
        "interpretation": "Experimental rainfall-driven scenario index, not calibrated flood probability or observed inundation.",
    }
