import math

import networkx as nx
import pandas as pd

from app.services.geospatial_service import get_geospatial_data
from app.services.routing_service import (
    _get_metric_nodes,
    _snap_node,
    _multigraph_weight,
    _valid_weight,
)
from app.services.spatial_scenario_service import (
    get_scenario_routing_graph,
    validate_horizon,
)


MAX_FACILITY_SNAP_DISTANCE_M = 500.0
CONNECTOR_SPEED_KMPH = 30.0

AFFIRMATIVE_STATUS = {
    "yes", "open", "active", "operational", "functional"
}

NEGATIVE_STATUS = {
    "no", "closed", "inactive", "demolished",
    "not operational", "non operational", "non-operational",
    "wrong location",
}


def _clean(value):
    if value is None or pd.isna(value):
        return None
    return str(value).strip()


def _truthy(value):
    if value is None or pd.isna(value):
        return False
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {
        "true", "1", "yes", "y", "t"
    }


def _facility_type(row):
    value = _clean(row.get("facility_type"))
    if not value:
        return "unknown"

    value = value.lower().replace(" ", "_")

    if value in {"hospital", "healthcare"}:
        return "hospital"

    if value in {
        "relief_centre",
        "relief_centre_gcc",
        "shelter",
    }:
        return "relief_centre"

    return "unknown"


def _facility_name(row):
    for field in (
        "name",
        "name_of_the_relief_centre",
        "facility_name",
    ):
        value = _clean(row.get(field))
        if value:
            return value

    return None


def _facility_id(row):
    for field in ("facility_id", "objectid", "s_no"):
        value = _clean(row.get(field))
        if value:
            return value

    return None


def _review_flags(row, facility_type, name, facility_id, status):
    flags = []

    if facility_type == "unknown":
        flags.append("UNKNOWN_FACILITY_TYPE")

    if not facility_id:
        flags.append("MISSING_FACILITY_ID")

    if not name:
        flags.append("MISSING_FACILITY_NAME")

    if _truthy(row.get("needs_review")):
        flags.append("SOURCE_NEEDS_REVIEW")

    if _truthy(row.get("road_snap_review")):
        flags.append("SOURCE_ROAD_SNAP_REVIEW")

    status_normalized = (status or "").strip().lower()

    if status_normalized not in AFFIRMATIVE_STATUS:
        if status_normalized in NEGATIVE_STATUS:
            flags.append("NEGATIVE_SOURCE_STATUS")
        else:
            flags.append("UNKNOWN_SOURCE_STATUS")

    remarks = _clean(row.get("remarks")) or ""
    if any(term in remarks.lower() for term in (
        "demolish", "wrong location", "closed",
        "not operational", "shifted", "relocated", "removed"
    )):
        flags.append("REVIEW_REMARKS")

    return flags


def _best_edge(graph, source, target, weight_field):
    options = graph.get_edge_data(source, target)

    if not options:
        raise RuntimeError(
            f"Missing graph edge {source} -> {target}"
        )

    valid_options = [
        (weight, edge)
        for edge in options.values()
        if (weight := _valid_weight(edge, weight_field)) is not None
    ]

    if not valid_options:
        raise RuntimeError(
            f"No valid {weight_field} weight for edge {source} -> {target}"
        )

    return min(valid_options, key=lambda item: item[0])[1]


def _network_distance(graph, path, weight_field):
    total = 0.0

    for source, target in zip(path[:-1], path[1:]):
        edge = _best_edge(graph, source, target, weight_field)
        length = edge.get("length_m")

        if length is not None and pd.notna(length):
            total += float(length)

    return total


def _scenario_exposure(graph, path, weight_field):
    sampled_scores = []
    categories = []
    coverages = []
    status_counts = {}
    unet_status_counts = {}
    for source, target in zip(path[:-1], path[1:]):
        edge = _best_edge(graph, source, target, weight_field)
        status = edge.get("scenario_risk_status", "UNKNOWN_COVERAGE")
        status_counts[status] = status_counts.get(status, 0) + 1
        unet_status = edge.get("unet_flood_status")
        if unet_status:
            unet_status_counts[unet_status] = unet_status_counts.get(unet_status, 0) + 1
        score = edge.get("scenario_mean_risk_score")
        category = edge.get("scenario_max_risk_category")
        coverage = edge.get("scenario_sample_coverage")
        if score is not None:
            sampled_scores.append(float(score))
        if category is not None:
            categories.append(int(category))
        if coverage is not None:
            coverages.append(float(coverage))
    return {
        "mean_rainfall_index": (
            round(sum(sampled_scores) / len(sampled_scores), 2)
            if sampled_scores else None
        ),
        "maximum_rainfall_category": max(categories) if categories else None,
        "sampled_edge_coverage": (
            round(sum(coverages) / len(coverages), 3) if coverages else 0.0
        ),
        "edge_status_counts": status_counts,
        "unet_edge_status_counts": unet_status_counts,
        "interpretation": "Sentinel-1 U-Net road exposure and experimental rainfall-index exposure are reported separately; neither is a live road-closure confirmation.",
    }


def _analyse_model(
    model_name,
    display_name,
    graph,
    weight_field,
    latitude,
    longitude,
    facilities,
    top_k,
    scenario_horizon="1h",
):
    incident_node, incident_snap = _snap_node(
        latitude,
        longitude,
        graph,
        model_name,
        "Incident",
        scenario_horizon,
    )

    # One single-source Dijkstra calculation serves every facility.
    distances, paths = nx.single_source_dijkstra(
        graph,
        source=incident_node,
        weight=_multigraph_weight(weight_field),
    )

    # Facility node IDs are precomputed against the base road graph. Flood
    # closures/directionality can make that one snap unreachable, so search
    # nearby routable nodes in the active (flood-weighted) graph and use the
    # best reachable connector for each facility.
    nodes_metric = _get_metric_nodes(model_name, scenario_horizon)
    facilities_metric = facilities.to_crs("EPSG:32644")
    node_index = nodes_metric.sindex
    node_ids = nodes_metric["node_id"].astype(int).to_numpy()
    node_geometries = nodes_metric.geometry.to_numpy()

    reachable = {
        "hospital": [],
        "relief_centre": [],
    }

    counts = {
        "total": len(facilities),
        "reachable": 0,
        "graph_unreachable": 0,
        "snap_too_far": 0,
        "snap_failed": 0,
        "recommendation_ready": 0,
        "review_required": 0,
        "invalid_or_unknown_type": 0,
    }

    for _, row in facilities_metric.iterrows():
        facility_type = _facility_type(row)
        name = _facility_name(row)
        facility_id = _facility_id(row)
        status = _clean(row.get("status"))

        flags = _review_flags(
            row, facility_type, name, facility_id, status
        )

        if facility_type == "unknown":
            counts["invalid_or_unknown_type"] += 1
            continue

        facility_point = row.geometry
        if facility_point is None or facility_point.is_empty:
            counts["snap_failed"] += 1
            continue
        candidate_positions = node_index.query(
            facility_point.buffer(MAX_FACILITY_SNAP_DISTANCE_M),
            predicate="intersects",
        )
        candidates = []
        for position in candidate_positions:
            facility_node_candidate = int(node_ids[position])
            if facility_node_candidate not in distances:
                continue
            snap_distance_candidate = float(
                facility_point.distance(node_geometries[position])
            )
            estimated_time = (
                float(distances[facility_node_candidate])
                + (incident_snap + snap_distance_candidate)
                / 1000.0 / CONNECTOR_SPEED_KMPH * 60.0
            )
            candidates.append((estimated_time, snap_distance_candidate, facility_node_candidate))

        if not candidates:
            counts["graph_unreachable"] += 1
            continue

        _, facility_snap, facility_node = min(candidates)
        if facility_snap > MAX_FACILITY_SNAP_DISTANCE_M:
            counts["snap_too_far"] += 1
            continue

        path = paths[facility_node]

        network_time = float(distances[facility_node])
        network_distance_m = _network_distance(
            graph, path, weight_field
        )

        connector_distance = incident_snap + facility_snap
        connector_time = (
            connector_distance / 1000.0
            / CONNECTOR_SPEED_KMPH * 60.0
        )

        recommendation_ready = len(flags) == 0

        if recommendation_ready:
            counts["recommendation_ready"] += 1
        else:
            counts["review_required"] += 1

        counts["reachable"] += 1

        facility_result = {
            "facility_id": facility_id,
            "name": name,
            "facility_type": facility_type,
            "source_status": status,
            "recommendation_ready": recommendation_ready,
            "review_flags": flags,
            "routing_status": "REACHABLE",
            "facility_node_id": facility_node,
            "facility_snap_distance_m": round(facility_snap, 2),
            "network_distance_km": round(
                network_distance_m / 1000.0, 3
            ),
            "network_travel_time_min": round(network_time, 3),
            "connector_distance_m": round(
                connector_distance, 2
            ),
            "connector_time_min": round(connector_time, 3),
            "estimated_total_time_min": round(
                network_time + connector_time, 3
            ),
            "rank": None,
        }
        if model_name == "ai_flood":
            facility_result["scenario_exposure"] = _scenario_exposure(
                graph, path, weight_field
            )
        reachable[facility_type].append(facility_result)

    for facility_type in ("hospital", "relief_centre"):
        reachable[facility_type].sort(
            key=lambda item: item["estimated_total_time_min"]
        )

        for rank, facility in enumerate(
            reachable[facility_type], start=1
        ):
            facility["rank"] = rank

        reachable[facility_type] = reachable[facility_type][:top_k]

    return {
        "model": display_name,
        "incident_node_id": incident_node,
        "incident_snap_distance_m": round(incident_snap, 2),
        "graph_reachable_nodes": len(distances),
        "hospitals": reachable["hospital"],
        "relief_centres": reachable["relief_centre"],
        "summary": counts,
    }


def find_nearest_facilities(latitude, longitude, top_k=5, scenario_horizon="1h"):
    scenario_horizon = validate_horizon(scenario_horizon)
    data = get_geospatial_data()
    scenario_graph, scenario_provenance = get_scenario_routing_graph(scenario_horizon)

    osm_result = _analyse_model(
        model_name="osm",
        display_name="OSM Hybrid Directed",
        graph=data.osm_graph,
        weight_field="travel_time_min",
        latitude=latitude,
        longitude=longitude,
        facilities=data.facilities,
        top_k=top_k,
        scenario_horizon=scenario_horizon,
    )

    flood_result = _analyse_model(
        model_name="ai_flood",
        display_name=f"U-Net + Experimental Rainfall Route · {scenario_horizon}",
        graph=scenario_graph,
        weight_field="flood_travel_time_min",
        latitude=latitude,
        longitude=longitude,
        facilities=data.facilities,
        top_k=top_k,
        scenario_horizon=scenario_horizon,
    )

    flood_result["scenario_horizon"] = scenario_horizon
    flood_result["scenario_provenance"] = scenario_provenance

    return {
        "status": "SUCCESS",
        "scenario_horizon": scenario_horizon,
        "osm": osm_result,
        "flood_aware": flood_result,
        "limitations": [
            "Travel times are graph-based estimates, not live traffic ETAs.",
            "Facility connector times assume a speed of 30 km/h.",
            "Facility status is source metadata, not live operational confirmation.",
            "Reachability does not establish operational suitability.",
            "Experimental rainfall-index cost weighting does not establish road flooding; scenario-based hard closures are not applied.",
            "Road segments outside the spatial scenario support are marked unknown and use the base road travel-time cost.",
            "OSM direction transfers are experimental and not independently field-verified.",
        ],
    }
