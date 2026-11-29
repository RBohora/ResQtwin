"""Find a non-empty AI flood-aware detour around a blocked road.
Run from the backend directory:
    $env:PYTHONPATH = (Get-Location).Path
    .\\venv\\Scripts\\python.exe .\\scripts\\validate_flood_detour.py
"""
import json
from types import SimpleNamespace

from app.services.geospatial_service import get_geospatial_data
from app.services.routing_service import compare_routes, _valid_weight


def has_valid_weight(options, field):
    return bool(options) and any(
        _valid_weight(attrs, field) is not None
        for attrs in options.values()
    )


def route_edge_pairs(route):
    features = route.get("geometry", {}).get("features", [])
    pairs = set()
    for feature in features:
        props = feature.get("properties", {})
        source = props.get("source_node")
        target = props.get("target_node")
        if source is not None and target is not None:
            pairs.add((source, target))
    return pairs


def is_nonempty_route(route):
    if route.get("status") != "ROUTE_FOUND":
        return False
    edges = route_edge_pairs(route)
    distance = route.get("distance_km")
    travel_time = route.get("travel_time_min")
    return (
        len(edges) > 0
        and isinstance(distance, (int, float)) and distance > 0
        and isinstance(travel_time, (int, float)) and travel_time > 0
    )


print("Loading geospatial datasets...")
data = get_geospatial_data()
osm = data.osm_graph
ai = data.ai_flood_graph

candidates = []
for source, target, key, attrs in ai.edges(keys=True, data=True):
    if str(attrs.get("flood_status", "")).upper() != "BLOCKED":
        continue
    if has_valid_weight(ai.get_edge_data(source, target), "flood_travel_time_min"):
        continue
    if not has_valid_weight(osm.get_edge_data(source, target), "travel_time_min"):
        continue
    if source not in osm or target not in osm:
        continue
    candidates.append((source, target, key))

print(f"Blocked directed edges with an OSM counterpart: {len(candidates)}")
print("Searching for a genuine non-empty alternative route...")

# Check a wider sample, but avoid running thousands of route comparisons at once.
MAX_CANDIDATES = min(len(candidates), 500)
for index, (source, target, key) in enumerate(candidates[:MAX_CANDIDATES], start=1):
    origin = SimpleNamespace(
        latitude=float(osm.nodes[source]["y"]),
        longitude=float(osm.nodes[source]["x"]),
    )
    destination = SimpleNamespace(
        latitude=float(osm.nodes[target]["y"]),
        longitude=float(osm.nodes[target]["x"]),
    )

    try:
        result = compare_routes(origin, destination)
    except Exception as exc:
        print(f"Candidate {index}: routing error: {exc}")
        continue

    osm_route = result.get("osm_route", {})
    ai_route = result.get("flood_aware_route", {})
    if not is_nonempty_route(osm_route) or not is_nonempty_route(ai_route):
        continue

    osm_edges = route_edge_pairs(osm_route)
    ai_edges = route_edge_pairs(ai_route)

    if (source, target) in osm_edges and (source, target) not in ai_edges:
        print(json.dumps({
            "candidate_number": index,
            "origin": {"latitude": origin.latitude, "longitude": origin.longitude},
            "destination": {"latitude": destination.latitude, "longitude": destination.longitude},
            "blocked_edge": {
                "source_node": source,
                "target_node": target,
                "edge_key": str(key),
            },
            "osm_route": {
                "distance_km": osm_route.get("distance_km"),
                "travel_time_min": osm_route.get("travel_time_min"),
                "route_edges": len(osm_edges),
            },
            "flood_aware_route": {
                "distance_km": ai_route.get("distance_km"),
                "travel_time_min": ai_route.get("travel_time_min"),
                "route_edges": len(ai_edges),
            },
            "validation": "PASS: both routes are non-empty; OSM uses the blocked edge; AI flood-aware route avoids it.",
        }, indent=2))
        break
else:
    print(json.dumps({
        "validation": "NOT YET PASSED",
        "reason": "No genuine non-empty alternative route found in the checked candidates.",
        "candidates_checked": MAX_CANDIDATES,
        "blocked_edges_available": len(candidates),
        "note": "This does not mean routing is broken; the next step is to inspect route snapping and connected alternatives for a suitable blocked edge.",
    }, indent=2))
