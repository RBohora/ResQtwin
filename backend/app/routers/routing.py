from fastapi import APIRouter

from app.schemas.routing import (
    RouteComparisonRequest,
    RouteComparisonResponse,
)
from app.services.routing_service import compare_routes


router = APIRouter(
    prefix="/api/v1/routing",
    tags=["Geospatial Routing"],
)


@router.post(
    "/compare",
    response_model=RouteComparisonResponse,
)
def compare_emergency_routes(request: RouteComparisonRequest):
    return compare_routes(
        request.origin,
        request.destination,
        scenario_horizon=request.scenario_horizon,
    )
