
from typing import Any, Optional

from pydantic import BaseModel, Field


class AIInferenceRequest(BaseModel):
    input_raster: str = Field(
        ...,
        description=(
            "GeoTIFF filename relative to backend/data/ai_inputs; "
            "band 1=VV and band 2=VH in linear sigma0."
        ),
    )

    threshold: float = Field(
        default=0.80,
        gt=0.0,
        lt=1.0,
        description="Flood classification threshold.",
    )

    demo_mode: bool = Field(
        default=False,
        description="True only for a synthetic interface demonstration.",
    )


class AIInferenceResponse(BaseModel):
    run_id: Optional[str] = None
    graph_update: Optional[dict[str, Any]] = None
    uncertainty: Optional[dict[str, Any]] = None
    model_version: Optional[str] = None
    inference_timestamp: Optional[str] = None
    status: str
    probability_raster: Optional[str] = None
    mask_raster: Optional[str] = None
    threshold: float = 0.80
    crs: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    valid_pixels: Optional[int] = None
    flood_pixels: Optional[int] = None
    predicted_area_km2: Optional[float] = None
    message: Optional[str] = None


class AIAssessmentRequest(BaseModel):
    input_raster: str = Field(
        ...,
        description="Input GeoTIFF filename inside backend/data/ai_inputs.",
    )

    latitude: float = Field(
        ...,
        ge=-90,
        le=90,
        description="Latitude for weather retrieval.",
    )

    longitude: float = Field(
        ...,
        ge=-180,
        le=180,
        description="Longitude for weather retrieval.",
    )

    threshold: float = Field(
        default=0.80,
        gt=0.0,
        lt=1.0,
    )

    location_id: str = Field(
        default="chennai_gcc",
        min_length=1,
        max_length=100,
    )


class AIAssessmentResponse(BaseModel):
    status: str
    assessment_version: Optional[str] = None
    assessment_timestamp: Optional[str] = None
    satellite_inference: dict[str, Any]
    satellite_assessment: dict[str, Any]
    environmental_assessment: dict[str, Any]
    weather_source_metadata: Optional[dict[str, Any]] = None
    fusion: dict[str, Any]
    human_layer: dict[str, Any]
    decision_support: Optional[dict[str, Any]] = None
    explainability: dict[str, Any]
    provenance: dict[str, Any]
    limitations: list[str]
