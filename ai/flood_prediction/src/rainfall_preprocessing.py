import json
from pathlib import Path

import numpy as np
import pandas as pd


INPUT_PATH = Path(
    "data/raw/chennai/rtdas/"
    "rainfall_tel_hr_tamil_nadu_sw_gw_tn_2021_2025.csv"
)

OUTPUT_DIR = Path(
    "data/processed/chennai/rainfall_preprocessing"
)

OBSERVATIONS_OUTPUT = OUTPUT_DIR / "station_observations_v1.csv"
AUDIT_OUTPUT = OUTPUT_DIR / "rainfall_quality_audit_v1.json"
METADATA_OUTPUT = OUTPUT_DIR / "station_metadata_v1.json"

EXTREME_RAINFALL_MM = 100.0

GCC_STATIONS = {
    "Chennai Mylapore (DGPOffice)",
    "RedHills",
    "SGSWRDC Campus (Tharamani site)",
}

TIMESTAMP_FORMAT = "%d-%m-%Y %H:%M"


def load_data():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Rainfall dataset not found: {INPUT_PATH}"
        )

    df = pd.read_csv(INPUT_PATH)

    required_columns = [
        "Station",
        "Agency",
        "Latitude",
        "Longitude",
        "Data Acquisition Time",
        "Telemetry Hourly Rainfall (mm)",
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Required columns missing: {missing}"
        )

    return df


def preprocess_observations(df):
    result = df.copy()

    result["parsed_timestamp"] = pd.to_datetime(
        result["Data Acquisition Time"],
        format=TIMESTAMP_FORMAT,
        errors="coerce",
    )

    result["rainfall_mm"] = pd.to_numeric(
        result["Telemetry Hourly Rainfall (mm)"],
        errors="coerce",
    )

    result["timestamp_valid"] = (
        result["parsed_timestamp"].notna()
    )

    result["rainfall_valid"] = (
        result["rainfall_mm"].notna()
        & np.isfinite(result["rainfall_mm"])
        & (result["rainfall_mm"] >= 0)
    )

    result["coordinates_valid"] = (
        result["Latitude"].between(-90, 90)
        & result["Longitude"].between(-180, 180)
    )

    result["extreme_reading_flag"] = (
        result["rainfall_valid"]
        & (result["rainfall_mm"] > EXTREME_RAINFALL_MM)
    )

    # Count duplicate timestamps within each station.
    result["duplicate_timestamp_flag"] = False

    valid_timestamp_rows = result["timestamp_valid"]

    duplicate_mask = result.loc[
        valid_timestamp_rows
    ].duplicated(
        subset=["Station", "parsed_timestamp"],
        keep=False,
    )

    result.loc[
        result.loc[valid_timestamp_rows].index,
        "duplicate_timestamp_flag",
    ] = duplicate_mask.to_numpy()

    # Calculate observation intervals independently per station.
    result["observation_gap_minutes"] = np.nan

    valid_rows = result.loc[
        result["timestamp_valid"]
    ].sort_values(
        ["Station", "parsed_timestamp"]
    )

    gaps = valid_rows.groupby(
        "Station"
    )["parsed_timestamp"].diff().dt.total_seconds() / 60

    result.loc[
        valid_rows.index,
        "observation_gap_minutes",
    ] = gaps

    result["non_hourly_gap_flag"] = (
        result["observation_gap_minutes"].notna()
        & (result["observation_gap_minutes"] != 60)
    )

    # Row-level quality is distinct from temporal feature readiness.
    result["row_quality_eligible"] = (
        result["timestamp_valid"]
        & result["rainfall_valid"]
        & result["coordinates_valid"]
        & ~result["extreme_reading_flag"]
        & ~result["duplicate_timestamp_flag"]
    )

    # Backward-compatible alias. This does not certify temporal suitability.
    result["feature_eligible"] = result["row_quality_eligible"]

    # Keep temporal features disabled until source semantics are verified.
    result["temporal_interval_verified"] = False
    result["measurement_semantics_verified"] = False
    result["temporal_feature_eligible"] = (
        result["row_quality_eligible"]
        & result["temporal_interval_verified"]
        & result["measurement_semantics_verified"]
    )

    result["quality_flags"] = ""

    flag_definitions = [
        ("invalid_timestamp", ~result["timestamp_valid"]),
        ("invalid_rainfall", ~result["rainfall_valid"]),
        ("invalid_coordinates", ~result["coordinates_valid"]),
        ("extreme_reading", result["extreme_reading_flag"]),
        ("duplicate_timestamp", result["duplicate_timestamp_flag"]),
        ("non_hourly_gap", result["non_hourly_gap_flag"]),
    ]

    for flag_name, condition in flag_definitions:
        result.loc[condition, "quality_flags"] = (
            result.loc[condition, "quality_flags"]
            .apply(
                lambda existing: (
                    f"{existing};{flag_name}"
                    if existing else flag_name
                )
            )
        )

    return result


def build_station_metadata(df):
    metadata = []

    for station, group in df.groupby("Station"):
        valid_timestamps = group.loc[
            group["timestamp_valid"],
            "parsed_timestamp",
        ]

        metadata.append({
            "station": station,
            "agency": (
                group["Agency"].dropna().iloc[0]
                if group["Agency"].notna().any()
                else None
            ),
            "latitude": (
                float(group["Latitude"].dropna().iloc[0])
                if group["Latitude"].notna().any()
                else None
            ),
            "longitude": (
                float(group["Longitude"].dropna().iloc[0])
                if group["Longitude"].notna().any()
                else None
            ),
            "agency_distinct_value_count": int(
                group["Agency"].dropna().nunique()
            ),
            "latitude_distinct_value_count": int(
                group["Latitude"].dropna().nunique()
            ),
            "longitude_distinct_value_count": int(
                group["Longitude"].dropna().nunique()
            ),
            "station_metadata_consistent": bool(
                group["Agency"].dropna().nunique() <= 1
                and group["Latitude"].dropna().nunique() <= 1
                and group["Longitude"].dropna().nunique() <= 1
            ),
            "record_count": int(len(group)),
            "valid_timestamp_count": int(
                group["timestamp_valid"].sum()
            ),
            "first_timestamp": (
                valid_timestamps.min().isoformat()
                if not valid_timestamps.empty else None
            ),
            "last_timestamp": (
                valid_timestamps.max().isoformat()
                if not valid_timestamps.empty else None
            ),
            "feature_eligible_count": int(
                group["feature_eligible"].sum()
            ),
            "extreme_reading_count": int(
                group["extreme_reading_flag"].sum()
            ),
            "duplicate_timestamp_count": int(
                group["duplicate_timestamp_flag"].sum()
            ),
        })

    return metadata


def build_audit(df):
    station_audits = []

    for station, group in df.groupby("Station"):
        valid_gaps = group[
            "observation_gap_minutes"
        ].dropna()

        station_audits.append({
            "station": station,
            "record_count": int(len(group)),
            "invalid_timestamp_count": int(
                (~group["timestamp_valid"]).sum()
            ),
            "invalid_rainfall_count": int(
                (~group["rainfall_valid"]).sum()
            ),
            "invalid_coordinate_count": int(
                (~group["coordinates_valid"]).sum()
            ),
            "extreme_reading_count": int(
                group["extreme_reading_flag"].sum()
            ),
            "duplicate_timestamp_count": int(
                group["duplicate_timestamp_flag"].sum()
            ),
            "non_hourly_gap_count": int(
                group["non_hourly_gap_flag"].sum()
            ),
            "row_quality_eligible_count": int(
                group["row_quality_eligible"].sum()
            ),
            "feature_eligible_count": int(
                group["feature_eligible"].sum()
            ),
            "temporal_feature_eligible_count": int(
                group["temporal_feature_eligible"].sum()
            ),
            "agency_distinct_value_count": int(
                group["Agency"].dropna().nunique()
            ),
            "latitude_distinct_value_count": int(
                group["Latitude"].dropna().nunique()
            ),
            "longitude_distinct_value_count": int(
                group["Longitude"].dropna().nunique()
            ),
            "station_metadata_consistent": bool(
                group["Agency"].dropna().nunique() <= 1
                and group["Latitude"].dropna().nunique() <= 1
                and group["Longitude"].dropna().nunique() <= 1
            ),
            "median_observation_gap_minutes": (
                float(valid_gaps.median())
                if not valid_gaps.empty else None
            ),
            "maximum_observation_gap_minutes": (
                float(valid_gaps.max())
                if not valid_gaps.empty else None
            ),
        })

    return {
        "dataset": str(INPUT_PATH),
        "agency": "Tamil Nadu SW GW",
        "timestamp_format": TIMESTAMP_FORMAT,
        "timestamp_timezone": "Not encoded in CSV; preserved as naive timestamps",
        "rainfall_unit": "mm (source column declaration)",
        "extreme_review_threshold_mm": EXTREME_RAINFALL_MM,
        "extreme_threshold_is_calibrated": False,
        "aggregation_performed": False,
        "spatial_interpolation_performed": False,
        "raw_observations_preserved": True,
        "missing_observations_treated_as_zero": False,
        "measurement_semantics_verified": False,
        "temporal_interval_verified": False,
        "temporal_feature_generation_enabled": False,
        "row_quality_eligible_count": int(
            df["row_quality_eligible"].sum()
        ),
        "temporal_feature_eligible_count": int(
            df["temporal_feature_eligible"].sum()
        ),
        "station_metadata_inconsistent_count": sum(
            not station["station_metadata_consistent"]
            for station in station_audits
        ),
        "total_records": int(len(df)),
        "gcc_station_records": int(
            df["Station"].isin(GCC_STATIONS).sum()
        ),
        "station_count": int(df["Station"].nunique()),
        "invalid_timestamp_count": int(
            (~df["timestamp_valid"]).sum()
        ),
        "invalid_rainfall_count": int(
            (~df["rainfall_valid"]).sum()
        ),
        "extreme_reading_count": int(
            df["extreme_reading_flag"].sum()
        ),
        "duplicate_timestamp_count": int(
            df["duplicate_timestamp_flag"].sum()
        ),
        "feature_eligible_count": int(
            df["feature_eligible"].sum()
        ),
        "stations": station_audits,
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = load_data()
    processed_df = preprocess_observations(raw_df)

    station_metadata = build_station_metadata(processed_df)
    audit = build_audit(processed_df)

    # Preserve every source record in the output.
    processed_df.to_csv(
        OBSERVATIONS_OUTPUT,
        index=False,
    )

    with METADATA_OUTPUT.open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            {
                "dataset": str(INPUT_PATH),
                "stations": station_metadata,
            },
            file,
            indent=4,
        )

    with AUDIT_OUTPUT.open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            audit,
            file,
            indent=4,
        )

    print("Rainfall preprocessing completed.")
    print(f"Total source records: {len(raw_df)}")
    print(
        "Output observations:",
        OBSERVATIONS_OUTPUT,
    )
    print("Quality audit:", AUDIT_OUTPUT)
    print("Station metadata:", METADATA_OUTPUT)
    print(
        "Extreme readings flagged:",
        audit["extreme_reading_count"],
    )
    print(
        "Feature-eligible observations:",
        audit["feature_eligible_count"],
    )


if __name__ == "__main__":
    main()
