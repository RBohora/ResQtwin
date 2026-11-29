from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import rasterio
from affine import Affine
from rasterio.features import geometry_mask, geometry_window, shapes
from pyproj import Transformer
from shapely.geometry import Point, box, mapping, shape
from shapely.ops import transform as transform_geometry, unary_union
from shapely.strtree import STRtree


DEFAULT_MERGE_GAP_M = 40.0
DEFAULT_LIMIT = 250
DISPLAY_GRID_TARGET_M = 50.0
DISPLAY_GRID_MIN_FLOOD_SHARE = 0.08
DISPLAY_GRID_MIN_FLOOD_PIXELS = 2
ISOLATED_CELL_AREA_MULTIPLIER = 1.5
SIMPLIFY_PIXEL_FRACTION = 0.5


def _read_metadata(run_folder: Path) -> dict:
    path = run_folder / "inference_metadata.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _project_geometry(geometry, transformer: Transformer):
    return transform_geometry(transformer.transform, geometry)


def _polygon_parts(geometry):
    if geometry.is_empty:
        return []
    if geometry.geom_type == "Polygon":
        return [geometry]
    if geometry.geom_type == "MultiPolygon":
        return list(geometry.geoms)
    if hasattr(geometry, "geoms"):
        return [part for item in geometry.geoms for part in _polygon_parts(item)]
    return []


def _tree_candidates(tree, source_geometries, geometry):
    """Support Shapely 1.x (geometry results) and 2.x (integer indices)."""
    candidates = tree.query(geometry)
    if len(candidates) == 0:
        return []
    if isinstance(candidates[0], (int, np.integer)):
        return [source_geometries[int(index)] for index in candidates]
    return list(candidates)


def _zone_statistics(mask_src, probability_src, context_src, zone):
    """Read just the saved raster window covered by a grouped display zone."""
    try:
        window = geometry_window(mask_src, [mapping(zone)])
    except Exception:
        return None

    height = int(window.height)
    width = int(window.width)
    if height <= 0 or width <= 0:
        return None

    inside = geometry_mask(
        [mapping(zone)],
        out_shape=(height, width),
        transform=mask_src.window_transform(window),
        invert=True,
        all_touched=False,
    )
    mask_ma = mask_src.read(1, window=window, masked=True)
    probability_ma = probability_src.read(1, window=window, masked=True)
    mask_values = np.asarray(mask_ma.data, dtype=np.float32)
    probability_values = np.asarray(probability_ma.data, dtype=np.float32)
    valid = (
        inside
        & ~np.ma.getmaskarray(mask_ma)
        & ~np.ma.getmaskarray(probability_ma)
        & np.isfinite(mask_values)
        & np.isfinite(probability_values)
        & (mask_values >= 0)
        & (mask_values <= 1)
        & (probability_values >= 0)
        & (probability_values <= 1)
    )
    flood_pixels = valid & (mask_values >= 0.5)
    flood_count = int(flood_pixels.sum())
    if flood_count == 0:
        return None

    flood_probabilities = probability_values[flood_pixels]
    stats = {
        "flood_pixel_count": flood_count,
        "valid_pixel_count": int(valid.sum()),
        "flood_pixel_share": float(flood_count / max(1, int(valid.sum()))),
        "mean_probability_of_flood_pixels": float(flood_probabilities.mean()),
        "max_probability_of_flood_pixels": float(flood_probabilities.max()),
        "spatial_context_available": False,
        "context_class_counts": None,
        "candidate_context_share": None,
        "permanent_water_share": None,
    }

    if context_src is not None:
        context_ma = context_src.read(1, window=window, masked=True)
        context_values = np.asarray(context_ma.data, dtype=np.uint8)
        context_valid = (
            flood_pixels
            & ~np.ma.getmaskarray(context_ma)
            & (context_values <= 4)
        )
        if context_valid.any():
            class_counts = {
                str(code): int(np.count_nonzero(context_valid & (context_values == code)))
                for code in range(5)
            }
            total = sum(class_counts.values())
            stats.update({
                "spatial_context_available": True,
                "context_class_counts": class_counts,
                "candidate_context_share": (class_counts["2"] + class_counts["4"]) / total,
                "permanent_water_share": (class_counts["3"] + class_counts["4"]) / total,
            })
    return stats


def build_flood_hotspot_geojson(
    run_folder: str | Path,
    run_id: str,
    *,
    merge_gap_m: float = DEFAULT_MERGE_GAP_M,
    limit: int = DEFAULT_LIMIT,
) -> dict:
    """Group nearby U-Net-positive raster cells into map-ready zone polygons.

    The original saved binary mask is never altered. For display, valid native
    pixels are aggregated to an approximately 50 m grid. A coarse cell is kept
    when at least two native pixels and at least 8% of its valid pixels are
    U-Net flood-class. The cell polygons are dissolved; a small buffer/erosion
    close then joins separated zones with gaps up to the requested distance.
    One-cell isolated zones remain Point features. Larger groups are polygons.

    This is an explicitly generalised visualisation of model indications, not
    an observed flood boundary or calibrated risk map. Flood-aware routing
    continues to sample the original full-resolution mask/probability rasters.
    """
    merge_gap_m = float(merge_gap_m)
    if not 0 <= merge_gap_m <= 200:
        raise ValueError("merge_gap_m must be between 0 and 200 metres")
    if not 1 <= int(limit) <= 500:
        raise ValueError("limit must be between 1 and 500")

    folder = Path(run_folder).resolve()
    mask_path = folder / "flood_mask.tif"
    probability_path = folder / "flood_probability.tif"
    context_path = folder / "spatial_context_mask_v2.tif"
    if not mask_path.is_file() or not probability_path.is_file():
        raise FileNotFoundError("This run does not contain both U-Net mask and probability rasters")

    saved_threshold = float(_read_metadata(folder).get("threshold", 0.8))
    features = []

    with rasterio.open(mask_path) as mask_src, rasterio.open(probability_path) as probability_src:
        if (
            mask_src.width != probability_src.width
            or mask_src.height != probability_src.height
            or mask_src.crs != probability_src.crs
            or mask_src.transform != probability_src.transform
        ):
            raise ValueError("U-Net mask and probability rasters are not on the same grid")
        if mask_src.crs is None or not mask_src.crs.is_projected:
            raise ValueError("Zone grouping requires a projected raster CRS in metres")
        units = (mask_src.crs.linear_units or "").lower()
        if units not in {"metre", "meter", "metres", "meters"}:
            raise ValueError(f"Zone grouping expected metre units, got {units or 'unknown'}")

        mask_ma = mask_src.read(1, masked=True)
        probability_ma = probability_src.read(1, masked=True)
        mask_values = np.asarray(mask_ma.data, dtype=np.float32)
        probability_values = np.asarray(probability_ma.data, dtype=np.float32)
        valid = (
            ~np.ma.getmaskarray(mask_ma)
            & ~np.ma.getmaskarray(probability_ma)
            & np.isfinite(mask_values)
            & np.isfinite(probability_values)
            & (mask_values >= 0)
            & (mask_values <= 1)
            & (probability_values >= 0)
            & (probability_values <= 1)
        )
        original_flood = valid & (mask_values >= 0.5)
        original_flood_pixels = int(original_flood.sum())
        if original_flood_pixels == 0:
            return {
                "type": "FeatureCollection",
                "name": "ResQTwin grouped U-Net flood indications",
                "run_id": run_id,
                "metadata": {
                    "returned_features": 0,
                    "candidate_zone_count": 0,
                    "original_flood_pixels": 0,
                    "merge_gap_m_requested": merge_gap_m,
                    "threshold": saved_threshold,
                    "interpretation": "No U-Net flood-class pixels were found in the valid raster domain.",
                },
                "features": [],
            }

        transform = mask_src.transform
        pixel_area_m2 = abs(float(transform.a * transform.e - transform.b * transform.d))
        if pixel_area_m2 <= 0:
            raise ValueError("Raster pixel area is invalid")
        pixel_size_m = float(np.sqrt(pixel_area_m2))
        coarse_factor = max(1, int(round(DISPLAY_GRID_TARGET_M / pixel_size_m)))
        coarse_pixel_size_m = pixel_size_m * coarse_factor
        simplify_m = max(1.0, pixel_size_m * SIMPLIFY_PIXEL_FRACTION)

        # Pad only the bottom/right edges to form whole display-grid cells.
        rows, cols = original_flood.shape
        coarse_rows = (rows + coarse_factor - 1) // coarse_factor
        coarse_cols = (cols + coarse_factor - 1) // coarse_factor
        padded_shape = (coarse_rows * coarse_factor, coarse_cols * coarse_factor)
        pad_rows = padded_shape[0] - rows
        pad_cols = padded_shape[1] - cols
        valid_padded = np.pad(valid, ((0, pad_rows), (0, pad_cols)), constant_values=False)
        flood_padded = np.pad(original_flood, ((0, pad_rows), (0, pad_cols)), constant_values=False)

        valid_counts = valid_padded.reshape(
            coarse_rows, coarse_factor, coarse_cols, coarse_factor
        ).sum(axis=(1, 3))
        flood_counts = flood_padded.reshape(
            coarse_rows, coarse_factor, coarse_cols, coarse_factor
        ).sum(axis=(1, 3))
        flood_shares = np.divide(
            flood_counts,
            valid_counts,
            out=np.zeros_like(flood_counts, dtype=np.float32),
            where=valid_counts > 0,
        )
        coarse_mask = (
            (valid_counts > 0)
            & (flood_counts >= DISPLAY_GRID_MIN_FLOOD_PIXELS)
            & (flood_shares >= DISPLAY_GRID_MIN_FLOOD_SHARE)
        )

        if not coarse_mask.any():
            return {
                "type": "FeatureCollection",
                "name": "ResQTwin grouped U-Net flood indications",
                "run_id": run_id,
                "metadata": {
                    "returned_features": 0,
                    "candidate_zone_count": 0,
                    "original_flood_pixels": original_flood_pixels,
                    "display_grid_cell_size_m": coarse_pixel_size_m,
                    "display_grid_min_flood_share": DISPLAY_GRID_MIN_FLOOD_SHARE,
                    "merge_gap_m_requested": merge_gap_m,
                    "threshold": saved_threshold,
                    "interpretation": "No display-grid cell passed the U-Net indication-density filter.",
                },
                "features": [],
            }

        coarse_transform = transform * Affine.scale(coarse_factor, coarse_factor)
        source_components = [
            shape(geometry_mapping)
            for geometry_mapping, _value in shapes(
                coarse_mask.astype(np.uint8),
                mask=coarse_mask,
                transform=coarse_transform,
                connectivity=8,
            )
        ]
        source_components = [
            component.buffer(0) if not component.is_valid else component
            for component in source_components
            if not component.is_empty
        ]
        raw_union = unary_union(source_components)

        if merge_gap_m > 0:
            radius_m = merge_gap_m / 2.0
            closed_union = raw_union.buffer(radius_m, resolution=2).buffer(-radius_m, resolution=2)
            grouped_union = unary_union([raw_union, closed_union])
        else:
            radius_m = 0.0
            grouped_union = raw_union

        raster_bounds = box(*mask_src.bounds)
        grouped_union = grouped_union.intersection(raster_bounds)
        zones = _polygon_parts(grouped_union)
        source_tree = STRtree(source_components) if source_components else None

        context_src = None
        if context_path.is_file():
            candidate = rasterio.open(context_path)
            if (
                candidate.width == mask_src.width
                and candidate.height == mask_src.height
                and candidate.crs == mask_src.crs
                and candidate.transform == mask_src.transform
            ):
                context_src = candidate
            else:
                candidate.close()

        try:
            transformer = Transformer.from_crs(mask_src.crs, "EPSG:4326", always_xy=True)
            for zone in zones:
                if not zone.is_valid:
                    zone = zone.buffer(0)
                if zone.is_empty:
                    continue
                zone = zone.simplify(simplify_m, preserve_topology=True)
                if zone.is_empty:
                    continue

                stats = _zone_statistics(mask_src, probability_src, context_src, zone)
                if not stats:
                    continue

                candidates = _tree_candidates(source_tree, source_components, zone) if source_tree else []
                source_component_count = sum(1 for item in candidates if item.intersects(zone))
                source_component_count = max(1, source_component_count)
                zone_area_km2 = float(zone.area / 1_000_000.0)
                one_display_cell_area = (coarse_pixel_size_m * coarse_pixel_size_m) / 1_000_000.0

                if zone_area_km2 <= one_display_cell_area * ISOLATED_CELL_AREA_MULTIPLIER:
                    output_geometry = _project_geometry(zone.centroid, transformer)
                    geometry_kind = "Point"
                else:
                    output_geometry = _project_geometry(zone, transformer)
                    geometry_kind = output_geometry.geom_type

                features.append({
                    "type": "Feature",
                    "id": f"{run_id}-zone-{len(features) + 1}",
                    "geometry": mapping(output_geometry),
                    "properties": {
                        "run_id": run_id,
                        "zone_type": "isolated_marker" if geometry_kind == "Point" else "merged_polygon",
                        "source_component_count": int(source_component_count),
                        "flood_pixel_count": stats["flood_pixel_count"],
                        "valid_pixel_count": stats["valid_pixel_count"],
                        "flood_pixel_share": stats["flood_pixel_share"],
                        "zone_area_km2": zone_area_km2,
                        "mean_probability_of_flood_pixels": stats["mean_probability_of_flood_pixels"],
                        "max_probability_of_flood_pixels": stats["max_probability_of_flood_pixels"],
                        "threshold": saved_threshold,
                        "merge_gap_m_requested": merge_gap_m,
                        "merge_gap_m_applied": merge_gap_m,
                        "display_grid_cell_size_m": coarse_pixel_size_m,
                        "display_grid_min_flood_share": DISPLAY_GRID_MIN_FLOOD_SHARE,
                        "spatial_context_available": stats["spatial_context_available"],
                        "context_class_counts": stats["context_class_counts"],
                        "candidate_context_share": stats["candidate_context_share"],
                        "permanent_water_share": stats["permanent_water_share"],
                        "classification_basis": "Aggregated connected cells where at least two original U-Net flood-class pixels and at least 8% of valid pixels are present; grouping is display-only",
                    },
                })
        finally:
            if context_src is not None:
                context_src.close()

    features.sort(
        key=lambda feature: (
            feature["properties"]["flood_pixel_count"],
            feature["properties"]["zone_area_km2"],
        ),
        reverse=True,
    )
    candidate_zone_count = len(features)
    truncated = candidate_zone_count > int(limit)
    features = features[: int(limit)]
    merged_zone_count = sum(
        1 for feature in features
        if feature["properties"]["source_component_count"] > 1
    )
    isolated_marker_count = sum(
        1 for feature in features
        if feature["geometry"]["type"] == "Point"
    )

    return {
        "type": "FeatureCollection",
        "name": "ResQTwin grouped U-Net flood-indication zones",
        "run_id": run_id,
        "metadata": {
            "returned_features": len(features),
            "candidate_zone_count": candidate_zone_count,
            "truncated": truncated,
            "original_flood_pixels": original_flood_pixels,
            "original_connected_cell_count": len(source_components),
            "merged_zone_count": merged_zone_count,
            "isolated_marker_count": isolated_marker_count,
            "merge_gap_m_requested": merge_gap_m,
            "merge_gap_m_applied": merge_gap_m,
            "source_pixel_size_m": pixel_size_m,
            "display_grid_cell_size_m": coarse_pixel_size_m,
            "display_grid_min_flood_share": DISPLAY_GRID_MIN_FLOOD_SHARE,
            "display_grid_min_flood_pixels": DISPLAY_GRID_MIN_FLOOD_PIXELS,
            "threshold": saved_threshold,
            "spatial_context_available": context_src is not None if 'context_src' in locals() else False,
            "source": "Saved Sentinel-1 U-Net binary-mask and probability rasters",
            "geometry_method": "Approximately 50 m U-Net indication grid, connected-cell polygon dissolve, and display-only gap closing",
            "routing_note": "These grouped geometries are for map display only. Flood-aware route weights continue to use the unmodified full-resolution U-Net mask and probability rasters sampled along directed road edges.",
            "interpretation": "Generalised U-Net model indications, not observed flood boundaries, live observations, calibrated flood-risk classes, or rainfall-risk zones.",
        },
        "features": features,
    }
