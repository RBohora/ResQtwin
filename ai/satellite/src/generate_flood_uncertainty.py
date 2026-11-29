from __future__ import annotations

import argparse
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio


FLOAT_NODATA = -9999.0


def same_grid(src_a, src_b):
    """Check whether two rasters share the same spatial grid."""
    return (
        src_a.crs == src_b.crs
        and src_a.width == src_b.width
        and src_a.height == src_b.height
        and np.allclose(
            tuple(src_a.transform),
            tuple(src_b.transform),
            rtol=0.0,
            atol=1e-9,
        )
    )


def write_raster_atomic(path, array, profile):
    """Write a raster to a temporary file, then publish it atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_name(
        f".{path.stem}.{uuid.uuid4().hex}.tmp.tif"
    )

    try:
        with rasterio.open(temporary_path, "w", **profile) as dst:
            dst.write(array.astype(np.float32), 1)

        os.replace(temporary_path, path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def calculate_stats(values):
    """Return JSON-serializable statistics for valid values."""
    return {
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
    }


def generate_uncertainty(
    probability_path: Path,
    output_dir: Path,
    candidate_path: Path | None = None,
) -> dict:
    probability_path = Path(probability_path).resolve()
    output_dir = Path(output_dir).resolve()

    if not probability_path.is_file():
        raise FileNotFoundError(
            f"Probability raster not found: {probability_path}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    entropy_path = output_dir / "flood_predictive_entropy.tif"
    confidence_path = output_dir / "flood_confidence_proxy.tif"
    candidate_entropy_path = (
        output_dir / "candidate_inundation_entropy.tif"
    )
    metadata_path = output_dir / "uncertainty_metadata.json"

    with rasterio.open(probability_path) as prob_src:
        if prob_src.count < 1:
            raise ValueError("Probability raster has no bands.")

        if prob_src.crs is None:
            raise ValueError("Probability raster has no CRS.")

        probability = prob_src.read(1).astype(np.float32)

        probability_valid = (
            (prob_src.dataset_mask() > 0)
            & np.isfinite(probability)
            & (probability >= 0.0)
            & (probability <= 1.0)
        )

        valid_count = int(probability_valid.sum())

        if valid_count == 0:
            raise ValueError("No valid probability pixels found.")

        # Preserve the existing Day 6 binary predictive entropy formula.
        p = np.clip(probability, 1e-7, 1.0 - 1e-7)

        entropy_values = -(
            p * np.log2(p)
            + (1.0 - p) * np.log2(1.0 - p)
        )

        # Preserve the existing Day 6 confidence proxy.
        confidence_values = np.abs(2.0 * probability - 1.0)

        entropy = np.full(
            probability.shape,
            FLOAT_NODATA,
            dtype=np.float32,
        )
        confidence = np.full(
            probability.shape,
            FLOAT_NODATA,
            dtype=np.float32,
        )

        entropy[probability_valid] = entropy_values[probability_valid]
        confidence[probability_valid] = confidence_values[probability_valid]

        profile = prob_src.profile.copy()
        profile.update(
            driver="GTiff",
            dtype="float32",
            count=1,
            nodata=FLOAT_NODATA,
            compress="deflate",
            predictor=2,
        )

        # Full-raster outputs do not depend on candidate-mask availability.
        write_raster_atomic(entropy_path, entropy, profile)
        write_raster_atomic(confidence_path, confidence, profile)

        candidate_result = {
            "status": "not_requested",
            "path": None,
            "valid_candidate_pixels": 0,
        }

        if candidate_path is not None:
            candidate_path = Path(candidate_path).resolve()

            if candidate_path.is_file():
                try:
                    with rasterio.open(candidate_path) as candidate_src:
                        if not same_grid(prob_src, candidate_src):
                            candidate_result["status"] = "skipped_grid_mismatch"
                        else:
                            candidate_values = candidate_src.read(1)
                            candidate_valid = (
                                candidate_src.dataset_mask() > 0
                            )

                            candidate_pixels = (
                                (candidate_values == 1)
                                & candidate_valid
                                & probability_valid
                            )

                            candidate_count = int(candidate_pixels.sum())

                            if candidate_count == 0:
                                candidate_result["status"] = (
                                    "skipped_no_valid_overlap"
                                )
                            else:
                                candidate_entropy = np.full(
                                    probability.shape,
                                    FLOAT_NODATA,
                                    dtype=np.float32,
                                )

                                candidate_entropy[candidate_pixels] = (
                                    entropy_values[candidate_pixels]
                                )

                                write_raster_atomic(
                                    candidate_entropy_path,
                                    candidate_entropy,
                                    profile,
                                )

                                candidate_result = {
                                    "status": "generated",
                                    "path": str(candidate_entropy_path),
                                    "valid_candidate_pixels": candidate_count,
                                    "entropy_statistics": calculate_stats(
                                        entropy_values[candidate_pixels]
                                    ),
                                }

                except Exception as exc:
                    # Candidate-specific analysis is optional.
                    candidate_result["status"] = "failed"
                    candidate_result["error"] = str(exc)
            else:
                candidate_result["status"] = "not_found"

    valid_entropy = entropy_values[probability_valid]
    valid_confidence = confidence_values[probability_valid]

    metadata = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_probability_raster": probability_path.name,
        "source_probability_path": str(probability_path),
        "crs": str(profile.get("crs")),
        "width": int(profile["width"]),
        "height": int(profile["height"]),
        "nodata": FLOAT_NODATA,
        "valid_probability_pixels": valid_count,
        "invalid_probability_pixels": int(
            probability_valid.size - valid_count
        ),
        "formulas": {
            "predictive_entropy": (
                "-p*log2(p) - (1-p)*log2(1-p), "
                "with p clipped to [1e-7, 1-1e-7]"
            ),
            "confidence_proxy": "abs(2*p - 1)",
        },
        "outputs": {
            "predictive_entropy": entropy_path.name,
            "confidence_proxy": confidence_path.name,
        },
        "statistics": {
            "predictive_entropy": calculate_stats(valid_entropy),
            "confidence_proxy": calculate_stats(valid_confidence),
        },
        "candidate_analysis": candidate_result,
        "limitations": [
            "Entropy is a model-score-derived uncertainty measure.",
            "Confidence is a model-score-derived confidence proxy.",
            "Neither is a calibrated probability of model error.",
            "Candidate inundation is not confirmed ground-truth flooding.",
            "NoData must not be interpreted as zero uncertainty.",
        ],
    }

    temporary_metadata = metadata_path.with_name(
        f".{metadata_path.stem}.{uuid.uuid4().hex}.tmp"
    )

    try:
        temporary_metadata.write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )
        os.replace(temporary_metadata, metadata_path)
    except Exception:
        temporary_metadata.unlink(missing_ok=True)
        raise

    print("Uncertainty generation completed.")
    print("Entropy:", entropy_path)
    print("Confidence:", confidence_path)
    print("Metadata:", metadata_path)
    print("Valid pixels:", valid_count)
    print("Candidate analysis:", candidate_result["status"])

    return metadata


def main():
    parser = argparse.ArgumentParser(
        description="Generate flood predictive entropy and confidence rasters."
    )
    parser.add_argument("--probability", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--candidate-mask", type=Path, default=None)

    args = parser.parse_args()

    generate_uncertainty(
        probability_path=args.probability,
        output_dir=args.output_dir,
        candidate_path=args.candidate_mask,
    )


if __name__ == "__main__":
    main()
