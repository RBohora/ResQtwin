
from functools import lru_cache
from math import isfinite
from collections import Counter

import geopandas as gpd
import networkx as nx
from shapely.geometry import Point, mapping

from app.services.geospatial_service import get_geospatial_data
from app.services.spatial_scenario_service import (
    get_scenario_routing_graph,
    validate_horizon,
)


MAX_SNAP_DISTANCE_M = 1000
METRIC_CRS = "EPSG:32644"


def _get_graph_config(model_name, scenario_horizon="1h"):
    data = get_geospatial_data()

    if model_name == "osm":
        return (
            data.osm_graph,
            "travel_time_min",
            "OSM Hybrid Directed",
        )

    if model_name == "ai_flood":
        scenario_horizon = validate_horizon(scenario_horizon)
        graph, _provenance = get_scenario_routing_graph(scenario_horizon)
        return (
            graph,
            "flood_travel_time_min",
            f"U-Net + Experimental Rainfall Route · {scenario_horizon}",
        )

    raise ValueError(f"Unsupported routing model: {model_name}")


def _valid_weight(edge_attrs, weight_field):
    """Return a valid non-negative finite travel time, or None."""
    if weight_field == "flood_travel_time_min":
        flood_status = str(edge_attrs.get("flood_status", "")).strip().upper()
        flood_blocked = str(edge_attrs.get("flood_blocked", "")).strip().lower()
        if flood_status == "BLOCKED" or flood_blocked in {"true", "1", "yes"}:
            return None

    raw_weight = edge_attrs.get(weight_field)

    try:
        weight = float(raw_weight)
    except (TypeError, ValueError):
        return None

    if not isfinite(weight) or weight < 0:
        return None

    return weight


def _multigraph_weight(weight_field):
    """Select the minimum valid weight among parallel directed edges."""

    def weight_function(source, target, parallel_edges):
        valid_weights = [
            weight
            for attrs in parallel_edges.values()
            if (weight := _valid_weight(attrs, weight_field)) is not None
        ]

        if not valid_weights:
            return None

        return min(valid_weights)

    return weight_function


@lru_cache(maxsize=4)
def _get_metric_nodes(model_name, scenario_horizon="1h"):
    graph, weight_field, _ = _get_graph_config(model_name, scenario_horizon)

    active_ids = set()

    for source, target, attrs in graph.edges(data=True):
        if _valid_weight(attrs, weight_field) is not None:
            active_ids.add(source)
            active_ids.add(target)

    road_nodes = get_geospatial_data().road_nodes

    candidates = road_nodes[
        road_nodes["node_id"]
        .astype(int)
        .isin(active_ids)
    ].copy()

    if candidates.empty:
        raise RuntimeError(
            f"No routable road nodes found for {model_name} graph."
        )

    return candidates.to_crs(METRIC_CRS)


def _snap_node(latitude, longitude, graph, model_name, label, scenario_horizon="1h"):
    nodes_metric = _get_metric_nodes(model_name, scenario_horizon)

    point = gpd.GeoSeries(
        [Point(longitude, latitude)],
        crs="EPSG:4326",
    ).to_crs(METRIC_CRS).iloc[0]

    nearest = nodes_metric.sindex.nearest(
        point,
        return_all=False,
        return_distance=True,
    )

    positions, distances = nearest
    position = int(positions[1][0])
    distance = float(distances[0])

    if distance > MAX_SNAP_DISTANCE_M:
        raise ValueError(
            f"{label} is {distance:.2f} m from the nearest road node; "
            f"maximum allowed distance is {MAX_SNAP_DISTANCE_M} m."
        )

    node_id = int(nodes_metric.iloc[position]["node_id"])

    if node_id not in graph:
        raise ValueError(f"No usable graph node found for {label}.")

    return node_id, distance


def _select_best_edge(edge_options, weight_field):
    """Select the same minimum valid parallel edge used by Dijkstra."""

    valid_edges = []

    for edge_key, attrs in edge_options.items():
        weight = _valid_weight(attrs, weight_field)

        if weight is not None:
            valid_edges.append((edge_key, attrs, weight))

    if not valid_edges:
        raise ValueError(
            f"No valid directed edge exists for weight field "
            f"'{weight_field}'."
        )

    return min(valid_edges, key=lambda item: item[2])


def _reconstruct_route(graph, route_nodes, weight_field):
    features = []
    total_distance_m = 0.0
    total_time_min = 0.0

    # These are the actual attribute names produced by
    # flood_graph_update_service.py.
    flood_metadata_fields = [
        "flood_status",
        "flood_fraction",
        "flood_probability_mean",
        "flood_probability_max",
        "flood_pct",
        "flood_valid_samples",
        "flood_total_samples",
        "flood_valid_coverage",
        "flood_affected",
        "flood_blocked",
        "flood_time_multiplier",
        "flood_travel_time_min",
        "uncertainty_category",
        "uncertainty_status",
        "scenario_horizon",
        "scenario_risk_status",
        "scenario_mean_risk_score",
        "scenario_max_risk_score",
        "scenario_max_risk_category",
        "scenario_sample_coverage",
        "scenario_route_cost_multiplier",
        "unet_flood_status",
        "unet_flood_time_multiplier",
    ]

    for source, target in zip(route_nodes[:-1], route_nodes[1:]):
        edge_options = graph.get_edge_data(source, target)

        if not edge_options:
            raise RuntimeError(
                f"Route edge {source} -> {target} is missing."
            )

        edge_key, edge, travel_time = _select_best_edge(
            edge_options,
            weight_field,
        )

        geometry = edge.get("geometry")

        if geometry is None or geometry.is_empty:
            raise ValueError(
                f"Missing geometry for directed edge {source} -> {target}."
            )

        source_point = Point(
            graph.nodes[source]["x"],
            graph.nodes[source]["y"],
        )

        target_point = Point(
            graph.nodes[target]["x"],
            graph.nodes[target]["y"],
        )

        start_point = Point(geometry.coords[0])
        end_point = Point(geometry.coords[-1])

        forward_error = (
            start_point.distance(source_point)
            + end_point.distance(target_point)
        )

        reverse_error = (
            end_point.distance(source_point)
            + start_point.distance(target_point)
        )

        if reverse_error < forward_error:
            raise ValueError(
                f"Directed edge geometry is reversed: {source} -> {target}. "
                "The service will not reverse a directed road."
            )

        length_m = float(edge["length_m"])

        total_distance_m += length_m
        total_time_min += travel_time

        properties = {
            "source_node": int(source),
            "target_node": int(target),
            "edge_key": edge_key,
            "length_m": length_m,
            "travel_time_min": travel_time,
        }

        # Include available flood metadata.
        for field in flood_metadata_fields:
            value = edge.get(field)

            if value is not None:
                properties[field] = value

        features.append({
            "type": "Feature",
            "geometry": mapping(geometry),
            "properties": properties,
        })

    return (
        {
            "type": "FeatureCollection",
            "features": features,
        },
        total_distance_m,
        total_time_min,
    )


def _calculate_route(origin, destination, model_name, scenario_horizon="1h"):
    graph, weight_field, display_name = _get_graph_config(model_name, scenario_horizon)

    try:
        origin_node, origin_snap = _snap_node(
            origin.latitude,
            origin.longitude,
            graph,
            model_name,
            "Origin",
            scenario_horizon,
        )

        destination_node, destination_snap = _snap_node(
            destination.latitude,
            destination.longitude,
            graph,
            model_name,
            "Destination",
            scenario_horizon,
        )

        route_nodes = nx.shortest_path(
            graph,
            source=origin_node,
            target=destination_node,
            weight=_multigraph_weight(weight_field),
            method="dijkstra",
        )

        geometry, distance_m, travel_time = _reconstruct_route(
            graph,
            route_nodes,
            weight_field,
        )

        return {
            "status": "ROUTE_FOUND",
            "model": display_name,
            "origin_node": origin_node,
            "destination_node": destination_node,
            "origin_snap_distance_m": round(origin_snap, 2),
            "destination_snap_distance_m": round(destination_snap, 2),
            "route_edges": len(route_nodes) - 1,
            "distance_km": round(distance_m / 1000, 3),
            "travel_time_min": round(travel_time, 3),
            "geometry": geometry,
        }

    except (ValueError, nx.NetworkXNoPath, nx.NodeNotFound) as exc:
        return {
            "status": "ROUTE_UNAVAILABLE",
            "model": display_name,
            "message": str(exc),
        }

def _audit_osm_route_against_flood_graph(osm_route, scenario_horizon="1h"):
    flood_graph, _provenance = get_scenario_routing_graph(scenario_horizon)

    counts = Counter()
    unmatched = 0

    if osm_route.get("status") != "ROUTE_FOUND":
        return "OSM flood audit unavailable: OSM route not found."

    features = osm_route["geometry"]["features"]

    for feature in features:
        props = feature["properties"]
        source = props["source_node"]
        target = props["target_node"]

        edge_options = flood_graph.get_edge_data(source, target)

        if not edge_options:
            unmatched += 1
            continue

        statuses = {
            attrs.get("flood_status", "UNKNOWN")
            for attrs in edge_options.values()
        }

        for status in statuses:
            counts[status] += 1

    return (
        f"OSM route flood audit: {dict(counts)}; "
        f"unmatched directed edges: {unmatched}; "
        f"OSM route edges checked: {len(features)}."
    )

def _flood_graph_provenance(scenario_horizon="1h"):
    graph, provenance = get_scenario_routing_graph(scenario_horizon)
    return {
        "source_run_id": graph.graph.get("flood_source_run_id"),
        "inference_timestamp": graph.graph.get("flood_inference_timestamp"),
        "sampling_spacing_m": graph.graph.get("flood_sampling_spacing_m"),
        "uncertainty_status": graph.graph.get("flood_uncertainty_status", "NOT_PROVIDED"),
        "directed_edges": graph.number_of_edges(),
        "scenario": provenance,
    }


def compare_routes(origin, destination, scenario_horizon="1h"):
    scenario_horizon = validate_horizon(scenario_horizon)
    osm_route = _calculate_route(origin, destination, "osm", scenario_horizon)
    flood_route = _calculate_route(origin, destination, "ai_flood", scenario_horizon)
    flood_graph_provenance = _flood_graph_provenance(scenario_horizon)

    osm_found = osm_route.get("status") == "ROUTE_FOUND"
    flood_found = flood_route.get("status") == "ROUTE_FOUND"

    if osm_found and flood_found:
        status = "SUCCESS"
    elif osm_found or flood_found:
        status = "PARTIAL_SUCCESS"
    else:
        status = "NO_ROUTE_FOUND"

    return {
        "status": status,
        "osm_route": osm_route,
        "flood_aware_route": flood_route,
        "flood_graph_provenance": flood_graph_provenance,
       "limitations": [
    _audit_osm_route_against_flood_graph(osm_route, scenario_horizon),
    "Latest Sentinel-1 U-Net road blocks and penalties are retained when available; the rainfall scenario adds a separate experimental travel-time cost and does not create hard closures.",
    "Unknown scenario coverage uses the base road travel-time cost and remains labelled unknown, not safe.",
    ]
    }
 
