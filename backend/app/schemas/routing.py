from typing import Literal

from pydantic import BaseModel, Field


class Coordinate(BaseModel):
    latitude: float = Field(..., ge=-90, le=90)
    longitude: float = Field(..., ge=-180, le=180)


class RouteComparisonRequest(BaseModel):
    origin: Coordinate
    destination: Coordinate
    scenario_horizon: Literal["1h", "3h", "6h"] = "1h"


class RouteResult(BaseModel):
    status: str
    model: str
    origin_node: int | None = None
    destination_node: int | None = None
    origin_snap_distance_m: float | None = None
    destination_snap_distance_m: float | None = None
    route_edges: int | None = None
    distance_km: float | None = None
    travel_time_min: float | None = None
    geometry: dict | None = None
    message: str | None = None


class FloodGraphProvenance(BaseModel):
    source_run_id: str | None = None
    inference_timestamp: str | None = None
    sampling_spacing_m: float | None = None
    uncertainty_status: str | None = None
    directed_edges: int | None = None
    scenario: dict | None = None


class RouteComparisonResponse(BaseModel):
    status: str
    osm_route: RouteResult
    flood_aware_route: RouteResult
    flood_graph_provenance: FloodGraphProvenance | None = None
    limitations: list[str] = Field(default_factory=list)
