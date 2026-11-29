
from dataclasses import dataclass
from functools import lru_cache
import pickle
from pathlib import Path

import geopandas as gpd
import networkx as nx

from app.core.config import (
    OSM_DIRECTED_EDGES_PATH,
    FLOOD_DIRECTED_EDGES_PATH,
    AI_FLOOD_DIRECTED_EDGES_PATH,
    ROAD_NODES_PATH,
    FACILITIES_PATH,
)


BACKEND_ROOT = Path(__file__).resolve().parents[2]
AI_FLOOD_GRAPH_STATE_PATH = (
    BACKEND_ROOT / "data" / "ai_outputs" / "latest_ai_flood_graph.pkl"
)


def _load_ai_flood_graph(edges_path, nodes):
    """Load the latest persisted AI flood graph, or the static base graph."""
    if AI_FLOOD_GRAPH_STATE_PATH.is_file():
        try:
            with AI_FLOOD_GRAPH_STATE_PATH.open("rb") as file:
                graph = pickle.load(file)
        except Exception as exc:
            # Do not silently fall back to stale flood data when a saved
            # assessment exists but cannot be restored.
            raise RuntimeError(
                f"Could not restore persisted AI flood graph: {AI_FLOOD_GRAPH_STATE_PATH}"
            ) from exc

        if not isinstance(graph, nx.MultiDiGraph):
            raise RuntimeError("Persisted AI flood graph is not a MultiDiGraph.")
        return graph

    return _load_directed_graph(edges_path, nodes)


@dataclass
class GeospatialData:
    osm_graph: nx.MultiDiGraph
    flood_graph: nx.MultiDiGraph
    ai_flood_graph: nx.MultiDiGraph
    road_nodes: gpd.GeoDataFrame
    facilities: gpd.GeoDataFrame


def _load_directed_graph(edges_path, nodes):
    """
    Load a directed multigraph while preserving:
    - Original node IDs and coordinates
    - Directed edge orientation
    - Parallel edges
    - Edge attributes
    - Original road geometries
    """
    if not edges_path.is_file():
        raise FileNotFoundError(
            f"Geospatial edge dataset not found: {edges_path}"
        )

    edges = gpd.read_file(edges_path)

    graph = nx.MultiDiGraph(crs="EPSG:4326")

    # Load road nodes and coordinates.
    for row in nodes.itertuples(index=False):
        node_id = int(row.node_id)

        graph.add_node(
            node_id,
            x=float(row.geometry.x),
            y=float(row.geometry.y),
        )

    # Load all directed edges, retaining parallel edges.
    for row in edges.itertuples(index=False):
        source = int(row.from_node)
        target = int(row.to_node)

        attributes = row._asdict()
        attributes.pop("Index", None)

        geometry = row.geometry
        attributes["geometry"] = geometry

        graph.add_edge(
            source,
            target,
            **attributes,
        )

    return graph


@lru_cache(maxsize=1)
def get_geospatial_data():
    """
    Load and cache all geospatial datasets for API reuse.

    The AI-derived flood graph is loaded separately from
    Shivanshu's original static flood graph.
    """
    print("Loading geospatial datasets...")

    road_nodes = gpd.read_file(ROAD_NODES_PATH)
    facilities = gpd.read_file(FACILITIES_PATH)

    print("Loading OSM directed graph...")
    osm_graph = _load_directed_graph(
        OSM_DIRECTED_EDGES_PATH,
        road_nodes,
    )

    print("Loading original flood directed graph...")
    flood_graph = _load_directed_graph(
        FLOOD_DIRECTED_EDGES_PATH,
        road_nodes,
    )

    print("Loading AI-derived flood directed graph...")
    ai_flood_graph = _load_ai_flood_graph(
        AI_FLOOD_DIRECTED_EDGES_PATH,
        road_nodes,
    )

    print("All geospatial datasets loaded successfully.")

    return GeospatialData(
        osm_graph=osm_graph,
        flood_graph=flood_graph,
        ai_flood_graph=ai_flood_graph,
        road_nodes=road_nodes,
        facilities=facilities,
    )
