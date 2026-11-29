from fastapi import APIRouter, HTTPException

from app.services.spatial_query_service import inspect_postgis_connection


router = APIRouter(
    prefix="/api/v1/geospatial",
    tags=["PostGIS Spatial Queries"],
)


@router.get("/health")
def geospatial_database_health():
    """Check the live PostgreSQL connection, PostGIS extension and core spatial tables."""
    try:
        return inspect_postgis_connection()
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"PostGIS database health check failed: {str(exc)}",
        ) from exc
