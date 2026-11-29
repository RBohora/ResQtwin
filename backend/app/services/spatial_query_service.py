
from sqlalchemy import text

from app.database.connection import engine


def inspect_postgis_connection():
    """Check PostgreSQL, PostGIS functions and the core geospatial schema.

    This verifies the spatial database connection only. NetworkX remains the
    shortest-path engine used by /api/v1/routing/compare.
    """
    expected_tables = (
        "road_nodes",
        "osm_directed_edges",
        "flood_directed_edges",
        "emergency_facilities",
    )

    with engine.connect() as connection:
        base = connection.execute(
            text("SELECT current_database() AS database, current_user AS database_user")
        ).mappings().one()

        postgis_version = None
        postgis_error = None
        query_functions_available = False
        query_function_error = None
        try:
            postgis_version = connection.execute(
                text("SELECT PostGIS_Full_Version()")
            ).scalar_one()
            probe = connection.execute(
                text("""
                    SELECT
                        ST_AsGeoJSON(ST_SetSRID(ST_MakePoint(:longitude, :latitude), 4326)) AS point_geojson,
                        ST_Distance(
                            ST_SetSRID(ST_MakePoint(:longitude, :latitude), 4326)::geography,
                            ST_SetSRID(ST_MakePoint(:longitude, :latitude), 4326)::geography
                        ) AS distance_m,
                        ST_DWithin(
                            ST_SetSRID(ST_MakePoint(:longitude, :latitude), 4326)::geography,
                            ST_SetSRID(ST_MakePoint(:longitude, :latitude), 4326)::geography,
                            1.0
                        ) AS within_one_metre
                """),
                {"latitude": 13.0827, "longitude": 80.2707},
            ).mappings().one()
            query_functions_available = bool(
                probe["point_geojson"] and probe["within_one_metre"]
                and float(probe["distance_m"]) == 0.0
            )
        except Exception as exc:
            postgis_error = str(exc).splitlines()[0][:300]
            query_function_error = postgis_error
            # A PostgreSQL statement error aborts the current transaction.
            # Roll it back before running the independent schema checks.
            connection.rollback()

        table_status = {}
        geometry_columns = {}
        for table_name in expected_tables:
            table_status[table_name] = bool(
                connection.execute(
                    text("SELECT to_regclass(:qualified_name) IS NOT NULL"),
                    {"qualified_name": f"geospatial.{table_name}"},
                ).scalar_one()
            )
            if table_status[table_name]:
                geometry_columns[table_name] = bool(
                    connection.execute(
                        text("""
                            SELECT EXISTS (
                                SELECT 1
                                FROM information_schema.columns
                                WHERE table_schema = 'geospatial'
                                  AND table_name = :table_name
                                  AND column_name = 'geometry'
                            )
                        """),
                        {"table_name": table_name},
                    ).scalar_one()
                )
            else:
                geometry_columns[table_name] = False

    missing_tables = [name for name, exists in table_status.items() if not exists]
    missing_geometry = [name for name, exists in geometry_columns.items() if not exists]
    ready = bool(
        postgis_version
        and query_functions_available
        and not missing_tables
        and not missing_geometry
    )

    if ready:
        status = "ready"
    elif postgis_version:
        status = "incomplete_spatial_schema"
    else:
        status = "postgres_connected_postgis_unavailable"

    return {
        "status": status,
        "connected": True,
        "database": base["database"],
        "database_user": base["database_user"],
        "postgis_available": postgis_version is not None,
        "postgis_version": postgis_version,
        "postgis_error": postgis_error,
        "spatial_query_functions_available": query_functions_available,
        "spatial_query_function_error": query_function_error,
        "spatial_tables": table_status,
        "geometry_columns": geometry_columns,
        "missing_spatial_tables": missing_tables,
        "missing_geometry_columns": missing_geometry,
        "routing_note": "PostGIS serves spatial-feature queries. Directed shortest-path routing is calculated by the separate NetworkX graph service.",
    }
