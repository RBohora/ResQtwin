import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_ROOT))

from sqlalchemy import text
import geopandas as gpd

from app.database.connection import engine
from app.core.config import (
    ROAD_NODES_PATH,
    OSM_DIRECTED_EDGES_PATH,
    FLOOD_DIRECTED_EDGES_PATH,
    FACILITIES_PATH,
)


SCHEMA = "geospatial"


def import_layer(name, path, selected_columns=None):
    print(f"\nLoading {name} from source...")

    gdf = gpd.read_file(path)

    if gdf.crs is None:
        raise ValueError(f"{name} has no coordinate reference system.")

    gdf = gdf.to_crs("EPSG:4326")

    if selected_columns:
        columns = [
            column for column in selected_columns
            if column in gdf.columns
        ]
        if gdf.geometry.name not in columns:
            columns.append(gdf.geometry.name)
        gdf = gdf[columns].copy()

    print(f"Records: {len(gdf):,}")
    print(f"CRS: {gdf.crs}")

    gdf.to_postgis(
        name=name,
        con=engine,
        schema=SCHEMA,
        if_exists="replace",
        index=False,
        chunksize=5000,
    )

    print(f"Imported {name} successfully.")



def create_spatial_indexes():
    indexes = {
        "road_nodes": "geometry",
        "osm_directed_edges": "geometry",
        "flood_directed_edges": "geometry",
        "emergency_facilities": "geometry",
    }

    with engine.begin() as connection:
        for table, geometry_column in indexes.items():
            connection.execute(text(
                f'CREATE INDEX IF NOT EXISTS "idx_{table}_geom" '
                f'ON "{SCHEMA}"."{table}" '
                f'USING GIST ("{geometry_column}")'
            ))

        connection.execute(text(
            'CREATE INDEX IF NOT EXISTS "idx_road_nodes_node_id" '
            f'ON "{SCHEMA}"."road_nodes" ("node_id")'
        ))

        for table in ("osm_directed_edges", "flood_directed_edges"):
            connection.execute(text(
                f'CREATE INDEX IF NOT EXISTS "idx_{table}_from_node" '
                f'ON "{SCHEMA}"."{table}" ("from_node")'
            ))
            connection.execute(text(
                f'CREATE INDEX IF NOT EXISTS "idx_{table}_to_node" '
                f'ON "{SCHEMA}"."{table}" ("to_node")'
            ))



def main():
    print("Starting ResQTwin PostGIS import...")

    with engine.begin() as connection:
        connection.execute(text(
            "CREATE EXTENSION IF NOT EXISTS postgis"
        ))
        connection.execute(text(
            f'CREATE SCHEMA IF NOT EXISTS "{SCHEMA}"'
        ))

        version = connection.execute(text(
            "SELECT PostGIS_Full_Version()"
        )).scalar_one()

        print(f"PostGIS available: {version}")

    import_layer(
        "road_nodes",
        ROAD_NODES_PATH,
        ["node_id", "geometry"],
    )

    import_layer(
        "osm_directed_edges",
        OSM_DIRECTED_EDGES_PATH,
        [
            "edge_id", "from_node", "to_node",
            "length_m", "edge_type", "speed_kmph",
            "travel_time_min", "direction_type",
            "direction_restricted", "direction_source",
            "routing_weight", "geometry",
        ],
    )

    import_layer(
        "flood_directed_edges",
        FLOOD_DIRECTED_EDGES_PATH,
        [
            "edge_id", "from_node", "to_node",
            "length_m", "travel_time_min",
            "flood_fraction", "flood_probability_mean",
            "flood_probability_max", "flood_affected",
            "flood_blocked", "flood_status",
            "flood_time_multiplier",
            "flood_travel_time_min",
            "uncertainty_category", "direction_type",
            "direction_restricted", "direction_source",
            "routing_weight", "geometry",
        ],
    )

    import_layer(
        "emergency_facilities",
        FACILITIES_PATH,
    )

    print("\nCreating spatial and routing indexes...")
    create_spatial_indexes()

    with engine.connect() as connection:
        print("\n=== POSTGIS IMPORT SUMMARY ===")

        for table in (
            "road_nodes",
            "osm_directed_edges",
            "flood_directed_edges",
            "emergency_facilities",
        ):
            count = connection.execute(text(
                f'SELECT COUNT(*) FROM "{SCHEMA}"."{table}"'
            )).scalar_one()

            print(f"{table}: {count:,} records")

        print("\nPostGIS version:")
        print(connection.execute(text(
            "SELECT PostGIS_Lib_Version()"
        )).scalar_one())

    print("\nPostGIS import completed successfully.")


if __name__ == "__main__":
    main()
