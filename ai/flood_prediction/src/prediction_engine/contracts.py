"""Input and output contracts for the experimental prediction engine."""
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from math import hypot, isclose, isfinite
from typing import Any, Optional


class ForecastHorizon(str, Enum):
    H1 = "1h"
    H3 = "3h"
    H6 = "6h"


class AvailabilityStatus(str, Enum):
    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"
    CONDITIONAL = "conditional"
    REJECTED = "rejected"


class SpatialRepresentation(str, Enum):
    NATIVE_GRID = "native_grid"
    POINT_SAMPLES = "point_samples"
    INTERPOLATED_GRID = "interpolated_grid"


class EvidenceType(str, Enum):
    SATELLITE = "satellite"
    ENVIRONMENTAL = "environmental"
    SPATIAL_RAINFALL = "spatial_rainfall"
    GEOGRAPHIC_CONTEXT = "geographic_context"


@dataclass(frozen=True)
class RasterMetadata:
    crs: str
    width: int
    height: int
    transform: tuple
    resolution_x: float
    resolution_y: float
    nodata: Optional[float] = None

    def __post_init__(self):
        if not self.crs.strip():
            raise ValueError("Raster CRS must not be empty.")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Raster dimensions must be positive.")
        if len(self.transform) != 6:
            raise ValueError("Transform must contain six affine coefficients.")
        if not all(isfinite(value) for value in self.transform):
            raise ValueError("Affine transform coefficients must be finite.")
        if (
            not isfinite(self.resolution_x) or not isfinite(self.resolution_y)
            or self.resolution_x <= 0 or self.resolution_y <= 0
        ):
            raise ValueError("Raster resolutions must be finite and positive.")
        tx = hypot(self.transform[0], self.transform[3])
        ty = hypot(self.transform[1], self.transform[4])
        if not isclose(self.resolution_x, tx, rel_tol=1e-8, abs_tol=1e-8):
            raise ValueError("Declared horizontal resolution does not match affine transform.")
        if not isclose(self.resolution_y, ty, rel_tol=1e-8, abs_tol=1e-8):
            raise ValueError("Declared vertical resolution does not match affine transform.")


@dataclass(frozen=True)
class SatelliteEvidence:
    probability_path: str
    mask_path: str
    uncertainty_path: Optional[str]
    acquisition_time: Optional[datetime]
    metadata: RasterMetadata
    source_id: str = "model1_unet"
    model_version: Optional[str] = None


@dataclass(frozen=True)
class RainfallEvidence:
    raster_path: str
    source_id: str
    units: Optional[str]
    temporal_semantics: Optional[str]
    issue_time: Optional[datetime]
    valid_time: Optional[datetime]
    metadata: RasterMetadata
    is_forecast: bool
    spatial_representation: SpatialRepresentation
    native_resolution_description: Optional[str] = None
    valid_start_time: Optional[datetime] = None


@dataclass(frozen=True)
class EnvironmentalEvidence:
    source_id: str
    assessment_time: Optional[datetime]
    score: Optional[float]
    category: Optional[str]
    available: bool
    warnings: tuple = field(default_factory=tuple)


@dataclass(frozen=True)
class PredictionRequest:
    issue_time: datetime
    horizon: ForecastHorizon
    satellite: Optional[SatelliteEvidence] = None
    rainfall: Optional[RainfallEvidence] = None
    environmental: Optional[EnvironmentalEvidence] = None
    geographic_context: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PredictionResult:
    horizon: ForecastHorizon
    status: AvailabilityStatus
    reason: str
    risk_score_path: Optional[str] = None
    risk_category_path: Optional[str] = None
    uncertainty_path: Optional[str] = None
    data_quality_path: Optional[str] = None
    metadata_path: Optional[str] = None
    warnings: tuple = field(default_factory=tuple)
