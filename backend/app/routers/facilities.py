from fastapi import APIRouter, HTTPException

from app.schemas.facilities import (
    FacilitySearchRequest,
    FacilitySearchResponse,
)
from app.services.facility_service import find_nearest_facilities


router = APIRouter(
    prefix="/api/v1/facilities",
    tags=["Emergency Facilities"],
)


@router.post(
    "/nearest",
    response_model=FacilitySearchResponse,
)
def nearest_emergency_facilities(request: FacilitySearchRequest):
    try:
        return find_nearest_facilities(
            latitude=request.latitude,
            longitude=request.longitude,
            top_k=request.top_k,
            scenario_horizon=request.scenario_horizon,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Facility accessibility analysis failed: {str(exc)}",
        )
