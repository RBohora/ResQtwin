from typing import Literal

from pydantic import BaseModel, Field


class FacilitySearchRequest(BaseModel):
    latitude: float = Field(..., ge=-90, le=90)
    longitude: float = Field(..., ge=-180, le=180)
    top_k: int = Field(default=5, ge=1, le=20)
    scenario_horizon: Literal["1h", "3h", "6h"] = "1h"


class FacilityResult(BaseModel):
    facility_id: str | None = None
    name: str | None = None
    facility_type: str
    source_status: str | None = None
    recommendation_ready: bool
    review_flags: list[str] = Field(default_factory=list)

    routing_status: str
    facility_node_id: int | None = None
    facility_snap_distance_m: float | None = None
    network_distance_km: float | None = None
    network_travel_time_min: float | None = None
    connector_distance_m: float | None = None
    connector_time_min: float | None = None
    estimated_total_time_min: float | None = None
    rank: int | None = None
    scenario_exposure: dict | None = None


class FacilityModelResult(BaseModel):
    model: str
    incident_node_id: int | None = None
    incident_snap_distance_m: float | None = None
    graph_reachable_nodes: int = 0
    hospitals: list[FacilityResult] = Field(default_factory=list)
    relief_centres: list[FacilityResult] = Field(default_factory=list)
    summary: dict = Field(default_factory=dict)
    scenario_horizon: str | None = None
    scenario_provenance: dict | None = None


class FacilitySearchResponse(BaseModel):
    status: str
    scenario_horizon: str = "1h"
    osm: FacilityModelResult
    flood_aware: FacilityModelResult
    limitations: list[str] = Field(default_factory=list)
