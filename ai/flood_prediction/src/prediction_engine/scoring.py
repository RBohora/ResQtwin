"""Experimental, non-probabilistic spatial flood-risk scoring."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RiskScoringConfig:
    """Explicit configuration for the experimental rainfall risk index."""

    reference_intensity_mm_hr: float = 50.0
    uncertainty_without_terrain: float = 20.0
    uncertainty_without_drainage: float = 15.0
    uncertainty_without_training_validation: float = 20.0

    def __post_init__(self):
        if not np.isfinite(self.reference_intensity_mm_hr):
            raise ValueError("Reference rainfall intensity must be finite.")
        if self.reference_intensity_mm_hr <= 0:
            raise ValueError("Reference rainfall intensity must be positive.")

        for value in (
            self.uncertainty_without_terrain,
            self.uncertainty_without_drainage,
            self.uncertainty_without_training_validation,
        ):
            if not np.isfinite(value) or not 0 <= value <= 100:
                raise ValueError("Uncertainty components must be between 0 and 100.")


def calculate_rainfall_risk(
    rainfall_mm_hr: np.ndarray,
    valid_mask: np.ndarray,
    config: RiskScoringConfig | None = None,
) -> np.ndarray:
    """Convert spatial rainfall intensity into an experimental 0-100 index.

    The index is a transparent linear normalization, not a flood probability.
    It does not represent calibrated inundation likelihood or water depth.
    """

    config = config or RiskScoringConfig()
    rainfall = np.asarray(rainfall_mm_hr, dtype=np.float32)
    valid = np.asarray(valid_mask, dtype=bool)

    if rainfall.shape != valid.shape:
        raise ValueError("Rainfall and validity mask shapes must match.")

    if not valid.any():
        raise ValueError("No valid rainfall pixels are available.")

    valid_values = rainfall[valid]

    if not np.isfinite(valid_values).all():
        raise ValueError("Valid rainfall pixels must be finite.")

    if np.any(valid_values < 0):
        raise ValueError("Rainfall intensity cannot be negative.")

    result = np.full(rainfall.shape, np.nan, dtype=np.float32)
    result[valid] = np.clip(
        rainfall[valid] / config.reference_intensity_mm_hr * 100.0,
        0.0,
        100.0,
    )

    return result


def classify_risk(risk_score: np.ndarray) -> np.ndarray:
    """Classify experimental risk index values.

    Categories: 0 unavailable, 1 low, 2 moderate, 3 high, 4 very high.
    Thresholds are provisional and require local validation.
    """

    score = np.asarray(risk_score, dtype=np.float32)
    categories = np.zeros(score.shape, dtype=np.uint8)
    valid = np.isfinite(score)

    categories[valid & (score < 25)] = 1
    categories[valid & (score >= 25) & (score < 50)] = 2
    categories[valid & (score >= 50) & (score < 75)] = 3
    categories[valid & (score >= 75)] = 4

    return categories


def calculate_uncertainty(
    valid_mask: np.ndarray,
    terrain_available: bool = False,
    drainage_available: bool = False,
    training_validation_available: bool = False,
    config: RiskScoringConfig | None = None,
) -> np.ndarray:
    """Create a transparent evidence-limitation index, not a probability."""

    config = config or RiskScoringConfig()
    valid = np.asarray(valid_mask, dtype=bool)

    uncertainty = 0.0

    if not terrain_available:
        uncertainty += config.uncertainty_without_terrain

    if not drainage_available:
        uncertainty += config.uncertainty_without_drainage

    if not training_validation_available:
        uncertainty += config.uncertainty_without_training_validation

    result = np.full(valid.shape, np.nan, dtype=np.float32)
    result[valid] = min(100.0, uncertainty)

    return result


def calculate_data_quality(valid_mask: np.ndarray) -> np.ndarray:
    """Encode input validity: 0 unavailable, 1 valid."""

    valid = np.asarray(valid_mask, dtype=bool)
    return valid.astype(np.uint8)
