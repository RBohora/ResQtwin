
import os
from pathlib import Path

from dotenv import load_dotenv


# ============================================================
# BACKEND CONFIGURATION
# ============================================================

BACKEND_ROOT = Path(__file__).resolve().parents[2]

# Load environment variables from backend/.env
load_dotenv(BACKEND_ROOT / ".env")


# ============================================================
# SHIVANSHU'S GEOSPATIAL SOURCE DATA
# ============================================================

_geospatial_dir = os.getenv("GEOSPATIAL_DATA_DIR")

if not _geospatial_dir:
    raise RuntimeError(
        "GEOSPATIAL_DATA_DIR is missing from backend/.env"
    )

GEOSPATIAL_ROOT = Path(_geospatial_dir).expanduser()

if not GEOSPATIAL_ROOT.is_dir():
    raise FileNotFoundError(
        f"Geospatial data directory does not exist: {GEOSPATIAL_ROOT}"
    )


# ============================================================
# SOURCE DATA DIRECTORIES
# ============================================================

EXPERIMENTAL_GRAPH_DIR = (
    GEOSPATIAL_ROOT
    / "data"
    / "processed"
    / "osm_direction_audit"
    / "experimental_graph"
)

GCC_DATA_DIR = (
    GEOSPATIAL_ROOT
    / "data"
    / "processed"
    / "gcc"
)


# ============================================================
# ORIGINAL GEOSPATIAL DATASETS
# ============================================================

OSM_DIRECTED_EDGES_PATH = (
    EXPERIMENTAL_GRAPH_DIR
    / "hybrid_directed_edges.geojson"
)

FLOOD_DIRECTED_EDGES_PATH = (
    EXPERIMENTAL_GRAPH_DIR
    / "hybrid_flood_directed_edges.geojson"
)

ROAD_NODES_PATH = (
    GCC_DATA_DIR
    / "road_nodes_final.geojson"
)

FACILITIES_PATH = (
    GCC_DATA_DIR
    / "facilities_validated.geojson"
)


# ============================================================
# AI-DERIVED FLOOD GRAPH
# ============================================================

AI_FLOOD_DIRECTED_EDGES_PATH = (
    BACKEND_ROOT
    / "data"
    / "geospatial_outputs"
    / "flood_directed_edges_ai.geojson"
)


# ============================================================
# DATA VALIDATION
# ============================================================

def validate_geospatial_files():
    """
    Return any missing original geospatial source files.
    """
    required_files = [
        OSM_DIRECTED_EDGES_PATH,
        FLOOD_DIRECTED_EDGES_PATH,
        ROAD_NODES_PATH,
        FACILITIES_PATH,
    ]

    return [
        path
        for path in required_files
        if not path.is_file()
    ]


def validate_ai_flood_graph():
    """
    Check whether the AI-derived flood graph exists.
    """
    return AI_FLOOD_DIRECTED_EDGES_PATH.is_file()
