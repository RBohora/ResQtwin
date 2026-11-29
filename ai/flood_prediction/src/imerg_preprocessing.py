
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import geopandas as gpd
import h5py
import numpy as np
from pyproj import Transformer
from shapely.geometry import box
from shapely.ops import transform, unary_union


# =============================================================
# PATHS AND CONFIGURATION
# =============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

IMERG_INPUT_DIR = (
    Path.home()
    / "Downloads"
    / "GPM_3IMERGHH_07-20261118_201431"
)

GCC_BOUNDARY_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "chennai"
    / "aoi"
    / "gcc_ward_boundary_2025.geojson"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "chennai"
    / "imerg_preprocessing"
)

ARCHIVE_PATH = (
    OUTPUT_DIR / "imerg_precipitation_features_v1.npz"
)

METADATA_PATH = (
    OUTPUT_DIR / "imerg_grid_metadata_v1.json"
)

AUDIT_PATH = (
    OUTPUT_DIR / "imerg_processing_audit_v1.json"
)


# Chennai extraction window.
MIN_LONGITUDE = 80.00
MAX_LONGITUDE = 80.40

MIN_LATITUDE = 12.80
MAX_LATITUDE = 13.30


EXPECTED_GRANULE_COUNT = 48
EXPECTED_INTERVAL_SECONDS = 1800

ROLLING_WINDOWS = {
    "1h": 2,
    "3h": 6,
    "6h": 12,
}

IMERG_EPOCH = datetime(
    1980,
    1,
    6,
    tzinfo=timezone.utc,
)


# =============================================================
# HDF5 VARIABLE READING
# =============================================================

def read_variable(dataset):
    """
    Read an IMERG HDF5 variable and convert its fill values
    into NaN.

    The returned array preserves the original dimension order.
    """

    values = np.asarray(dataset[()], dtype=np.float32)

    fill_value = dataset.attrs.get(
        "_FillValue",
        dataset.attrs.get("CodeMissingValue"),
    )

    if fill_value is not None:
        fill_value = float(np.asarray(fill_value).reshape(-1)[0])
        values[values == fill_value] = np.nan

    values[~np.isfinite(values)] = np.nan

    return values


# =============================================================
# TIME METADATA
# =============================================================

def get_timestamp_bounds(grid):
    """
    Decode IMERG time_bnds.

    IMERG time values use seconds since 1980-01-06 UTC.
    """

    time_bounds = np.asarray(
        grid["time_bnds"][()],
        dtype=np.float64,
    )

    if time_bounds.shape != (1, 2):
        raise ValueError(
            f"Unexpected time_bnds shape: {time_bounds.shape}"
        )

    start_seconds = float(time_bounds[0, 0])
    end_seconds = float(time_bounds[0, 1])

    start = IMERG_EPOCH + timedelta(
        seconds=start_seconds
    )

    end = IMERG_EPOCH + timedelta(
        seconds=end_seconds
    )

    if end <= start:
        raise ValueError("Invalid IMERG time bounds.")

    return start, end


# =============================================================
# ROLLING RAINFALL ACCUMULATION
# =============================================================

def calculate_rolling_accumulation(
    half_hour_depth,
    valid_mask,
    window_size,
):
    """
    Calculate rolling rainfall accumulation.

    Each IMERG half-hourly precipitation rate is converted
    into half-hour rainfall depth before this function runs.

    A window is valid only if every timestep in that window
    has valid rainfall data.

    Missing rainfall is never treated as zero.
    """

    if half_hour_depth.shape != valid_mask.shape:
        raise ValueError(
            "Rainfall and validity arrays have different shapes."
        )

    if window_size <= 0:
        raise ValueError("Window size must be positive.")

    time_count = half_hour_depth.shape[0]

    output_count = time_count - window_size + 1

    if output_count <= 0:
        return np.empty(
            (0, *half_hour_depth.shape[1:]),
            dtype=np.float32,
        )

    output = np.full(
        (
            output_count,
            *half_hour_depth.shape[1:],
        ),
        np.nan,
        dtype=np.float32,
    )

    for index in range(output_count):

        window_values = half_hour_depth[
            index:index + window_size
        ]

        window_validity = valid_mask[
            index:index + window_size
        ]

        complete_window = np.all(
            window_validity,
            axis=0,
        )

        accumulated = np.sum(
            window_values,
            axis=0,
            dtype=np.float64,
        )

        output[index][complete_window] = (
            accumulated[complete_window].astype(np.float32)
        )

    return output


# =============================================================
# GCC POLYGON OVERLAP
# =============================================================

def build_gcc_overlap(
    longitude,
    latitude,
    longitude_bounds,
    latitude_bounds,
):
    """
    Calculate the intersection between IMERG grid cells
    and the GCC boundary.

    Areas are calculated in EPSG:6933.

    Returns:
        overlap_fraction
        intersection_area
        gcc_area
    """

    if not GCC_BOUNDARY_PATH.exists():
        raise FileNotFoundError(
            f"GCC boundary not found: {GCC_BOUNDARY_PATH}"
        )

    boundary = gpd.read_file(GCC_BOUNDARY_PATH)

    if boundary.empty:
        raise ValueError("GCC boundary file is empty.")

    if boundary.crs is None:
        raise ValueError(
            "GCC boundary CRS is missing."
        )

    boundary = boundary.to_crs("EPSG:6933")

    gcc_geometry = unary_union(
        boundary.geometry
    )

    if gcc_geometry.is_empty:
        raise ValueError(
            "GCC boundary geometry is empty."
        )

    gcc_area = float(gcc_geometry.area)

    if gcc_area <= 0:
        raise ValueError(
            "GCC boundary has invalid area."
        )

    transformer = Transformer.from_crs(
        "EPSG:4326",
        "EPSG:6933",
        always_xy=True,
    )

    def project_geometry(geometry):
        return transform(
            transformer.transform,
            geometry,
        )

    overlap_fraction = np.zeros(
        (
            len(longitude),
            len(latitude),
        ),
        dtype=np.float32,
    )

    intersection_area = np.zeros(
        (
            len(longitude),
            len(latitude),
        ),
        dtype=np.float64,
    )

    for lon_index in range(len(longitude)):

        lon_min = float(
            longitude_bounds[lon_index, 0]
        )

        lon_max = float(
            longitude_bounds[lon_index, 1]
        )

        for lat_index in range(len(latitude)):

            lat_min = float(
                latitude_bounds[lat_index, 0]
            )

            lat_max = float(
                latitude_bounds[lat_index, 1]
            )

            cell = box(
                lon_min,
                lat_min,
                lon_max,
                lat_max,
            )

            projected_cell = project_geometry(cell)

            cell_area = float(
                projected_cell.area
            )

            if cell_area <= 0:
                continue

            intersection = projected_cell.intersection(
                gcc_geometry
            )

            intersected_area = float(
                intersection.area
            )

            fraction = (
                intersected_area / cell_area
            )

            overlap_fraction[
                lon_index,
                lat_index,
            ] = np.float32(
                np.clip(fraction, 0.0, 1.0)
            )

            intersection_area[
                lon_index,
                lat_index,
            ] = intersected_area

    return (
        overlap_fraction,
        intersection_area,
        gcc_area,
    )


# =============================================================
# MAIN PREPROCESSING PIPELINE
# =============================================================

def main():

    print("=" * 65)
    print("IMERG PREPROCESSING")
    print("=" * 65)

    # ---------------------------------------------------------
    # Validate input paths
    # ---------------------------------------------------------

    if not IMERG_INPUT_DIR.exists():
        raise FileNotFoundError(
            f"IMERG input directory not found: {IMERG_INPUT_DIR}"
        )

    if not GCC_BOUNDARY_PATH.exists():
        raise FileNotFoundError(
            f"GCC boundary not found: {GCC_BOUNDARY_PATH}"
        )

    files = sorted(
        IMERG_INPUT_DIR.glob("*.HDF5")
    )

    if not files:
        raise FileNotFoundError(
            "No HDF5 granules found."
        )

    # This input directory represents the verified
    # 13 November 2021 dataset.
    if len(files) != EXPECTED_GRANULE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_GRANULE_COUNT} "
            f"half-hour granules, found {len(files)}"
        )

    print("Input granules:", len(files))

    # ---------------------------------------------------------
    # Initialize data containers
    # ---------------------------------------------------------

    precipitation_records = []
    quality_records = []
    error_records = []
    liquid_records = []
    timestamps = []

    reference_lon = None
    reference_lat = None

    reference_lon_bounds = None
    reference_lat_bounds = None

    # ---------------------------------------------------------
    # Read and extract each HDF5 granule
    # ---------------------------------------------------------

    for file_index, file in enumerate(files, start=1):

        print(
            f"Processing {file_index}/{len(files)}: "
            f"{file.name}"
        )

        with h5py.File(file, "r") as hdf:

            grid = hdf["Grid"]

            lon = np.asarray(
                grid["lon"][()],
                dtype=np.float64,
            )

            lat = np.asarray(
                grid["lat"][()],
                dtype=np.float64,
            )

            lon_bounds = np.asarray(
                grid["lon_bnds"][()],
                dtype=np.float64,
            )

            lat_bounds = np.asarray(
                grid["lat_bnds"][()],
                dtype=np.float64,
            )

            # -------------------------------------------------
            # Select Chennai grid indices
            # -------------------------------------------------

            lon_indices = np.where(
                (lon >= MIN_LONGITUDE)
                & (lon <= MAX_LONGITUDE)
            )[0]

            lat_indices = np.where(
                (lat >= MIN_LATITUDE)
                & (lat <= MAX_LATITUDE)
            )[0]

            if (
                len(lon_indices) == 0
                or len(lat_indices) == 0
            ):
                raise ValueError(
                    f"No Chennai cells found in {file.name}"
                )

            current_lon = lon[lon_indices]
            current_lat = lat[lat_indices]

            current_lon_bounds = (
                lon_bounds[lon_indices]
            )

            current_lat_bounds = (
                lat_bounds[lat_indices]
            )

            # -------------------------------------------------
            # Validate grid consistency
            # -------------------------------------------------

            if reference_lon is None:

                reference_lon = current_lon.copy()
                reference_lat = current_lat.copy()

                reference_lon_bounds = (
                    current_lon_bounds.copy()
                )

                reference_lat_bounds = (
                    current_lat_bounds.copy()
                )

            else:

                grid_matches = (
                    np.array_equal(
                        reference_lon,
                        current_lon,
                    )
                    and np.array_equal(
                        reference_lat,
                        current_lat,
                    )
                    and np.array_equal(
                        reference_lon_bounds,
                        current_lon_bounds,
                    )
                    and np.array_equal(
                        reference_lat_bounds,
                        current_lat_bounds,
                    )
                )

                if not grid_matches:
                    raise ValueError(
                        f"Grid mismatch detected in {file.name}"
                    )

            # -------------------------------------------------
            # Validate timestamp bounds
            # -------------------------------------------------

            start, end = get_timestamp_bounds(grid)

            duration = (
                end - start
            ).total_seconds()

            if duration != EXPECTED_INTERVAL_SECONDS:
                raise ValueError(
                    f"Unexpected granule duration: {file.name}"
                )

            # -------------------------------------------------
            # Read selected Chennai cells
            # -------------------------------------------------

            # Source dimensions are:
            # (time, longitude, latitude)

            selection = np.ix_(
                lon_indices,
                lat_indices,
            )

            precipitation = read_variable(
                grid["precipitation"]
            )[0][selection]

            quality = read_variable(
                grid["precipitationQualityIndex"]
            )[0][selection]

            random_error = read_variable(
                grid["randomError"]
            )[0][selection]

            liquid = read_variable(
                grid["probabilityLiquidPrecipitation"]
            )[0][selection]

            # -------------------------------------------------
            # Validate precipitation
            # -------------------------------------------------

            negative_values = (
                np.isfinite(precipitation)
                & (precipitation < 0)
            )

            precipitation[negative_values] = np.nan

            # Preserve source variables separately.
            precipitation_records.append(
                precipitation
            )

            quality_records.append(
                quality
            )

            error_records.append(
                random_error
            )

            liquid_records.append(
                liquid
            )

            timestamps.append(start)

    # =========================================================
    # TEMPORAL VALIDATION
    # =========================================================

    order = np.argsort(
        np.array([
            timestamp.timestamp()
            for timestamp in timestamps
        ])
    )

    timestamps = [
        timestamps[index]
        for index in order
    ]

    precipitation = np.stack(
        [
            precipitation_records[index]
            for index in order
        ]
    ).astype(np.float32)

    quality = np.stack(
        [
            quality_records[index]
            for index in order
        ]
    ).astype(np.float32)

    random_error = np.stack(
        [
            error_records[index]
            for index in order
        ]
    ).astype(np.float32)

    liquid_probability = np.stack(
        [
            liquid_records[index]
            for index in order
        ]
    ).astype(np.float32)

    # ---------------------------------------------------------
    # Duplicate timestamp check
    # ---------------------------------------------------------

    if len(set(timestamps)) != len(timestamps):
        raise ValueError(
            "Duplicate granule timestamps detected."
        )

    # ---------------------------------------------------------
    # Missing or irregular interval check
    # ---------------------------------------------------------

    gaps = [
        (
            timestamps[index + 1]
            - timestamps[index]
        ).total_seconds()
        for index in range(len(timestamps) - 1)
    ]

    if any(
        gap != EXPECTED_INTERVAL_SECONDS
        for gap in gaps
    ):
        raise ValueError(
            "Missing or irregular half-hour intervals detected."
        )

    # ---------------------------------------------------------
    # Verify exact coverage
    # ---------------------------------------------------------

    if timestamps[0] != datetime(
        2021, 11, 13, 0, 0,
        tzinfo=timezone.utc,
    ):
        raise ValueError(
            "Unexpected first granule timestamp."
        )

    final_time_end = (
        timestamps[-1]
        + timedelta(seconds=EXPECTED_INTERVAL_SECONDS)
    )

    if final_time_end != datetime(
        2021, 11, 14, 0, 0,
        tzinfo=timezone.utc,
    ):
        raise ValueError(
            "Unexpected final granule end timestamp."
        )

    # ---------------------------------------------------------
    # Build valid precipitation mask
    # ---------------------------------------------------------

    precipitation_valid = (
        np.isfinite(precipitation)
        & (precipitation >= 0)
    )

    # ---------------------------------------------------------
    # Convert mm/hr rate into half-hour rainfall depth
    # ---------------------------------------------------------

    half_hour_depth = (
        precipitation * 0.5
    ).astype(np.float32)

    half_hour_depth[
        ~precipitation_valid
    ] = np.nan

    # =========================================================
    # RAINFALL ACCUMULATION FEATURES
    # =========================================================

    rolling_outputs = {}

    for name, window in ROLLING_WINDOWS.items():

        rolling_outputs[name] = (
            calculate_rolling_accumulation(
                half_hour_depth,
                precipitation_valid,
                window,
            )
        )

    # =========================================================
    # GCC SPATIAL OVERLAP
    # =========================================================

    (
        overlap_fraction,
        intersection_area,
        gcc_area,
    ) = build_gcc_overlap(
        reference_lon,
        reference_lat,
        reference_lon_bounds,
        reference_lat_bounds,
    )

    intersecting_cells = (
        overlap_fraction > 0
    )

    # =========================================================
    # SAVE OUTPUTS
    # =========================================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp_strings = np.array([
        timestamp.isoformat()
        for timestamp in timestamps
    ])

    # ---------------------------------------------------------
    # Compressed feature archive
    # ---------------------------------------------------------

    np.savez_compressed(
        ARCHIVE_PATH,

        longitude=reference_lon,
        latitude=reference_lat,

        longitude_bounds=reference_lon_bounds,
        latitude_bounds=reference_lat_bounds,

        timestamps_utc=timestamp_strings,

        precipitation_rate_mm_per_hour=precipitation,

        half_hour_depth_mm=half_hour_depth,

        precipitation_quality_index=quality,

        random_error_mm_per_hour=random_error,

        probability_liquid_precipitation_percent=(
            liquid_probability
        ),

        precipitation_valid_mask=precipitation_valid,

        gcc_overlap_fraction=overlap_fraction,

        gcc_intersection_area_m2=intersection_area,

        gcc_intersecting_cells=intersecting_cells,

        accumulation_1h_mm=rolling_outputs["1h"],

        accumulation_3h_mm=rolling_outputs["3h"],

        accumulation_6h_mm=rolling_outputs["6h"],
    )

    # =========================================================
    # METADATA
    # =========================================================

    metadata = {

        "product": (
            "GPM IMERG Final Precipitation L3 Half Hourly"
        ),

        "short_name": "GPM_3IMERGHH",

        "version": "V07B",

        "source_files": [
            file.name
            for file in files
        ],

        "source_directory": str(
            IMERG_INPUT_DIR
        ),

        "precipitation_units": "mm/hr",

        "derived_half_hour_depth_units": "mm",

        "native_spatial_resolution": "0.1 degree",

        "native_grid_preserved": True,

        "output_is_not_10m_rainfall": True,

        "array_dimension_order": [
            "time",
            "longitude",
            "latitude",
        ],

        "timestamp_timezone": "UTC",

        "time_interval_seconds": (
            EXPECTED_INTERVAL_SECONDS
        ),

        "time_start": timestamp_strings[0],

        # Actual end of the final granule,
        # not its start timestamp.
        "time_end": (
            final_time_end.isoformat()
        ),

        "longitude_centres": (
            reference_lon.tolist()
        ),

        "latitude_centres": (
            reference_lat.tolist()
        ),

        "gcc_area_km2": (
            gcc_area / 1_000_000
        ),

        "gcc_overlap_method": (
            "Projected cell-polygon intersection area "
            "divided by projected cell area, EPSG:6933"
        ),

        "quality_index_interpretation": (
            "Qualitative skill indicator; not a probability."
        ),

        "random_error_interpretation": (
            "RMS error estimate in mm/hr; preserved separately."
        ),

        "accumulation_method": (
            "Rolling sums of half-hour rainfall depths. "
            "All intervals in a window must be valid."
        ),

        "temporal_coverage_complete": True,

        "expected_granule_count": (
            EXPECTED_GRANULE_COUNT
        ),
    }

    # =========================================================
    # PROCESSING AUDIT
    # =========================================================

    audit = {

        "granule_count": len(files),

        "unique_timestamp_count": len(
            set(timestamps)
        ),

        "missing_temporal_intervals": 0,

        "irregular_temporal_intervals": 0,

        "all_granules_validated": True,

        "grid_shape": list(
            precipitation.shape[1:]
        ),

        "time_shape": int(
            precipitation.shape[0]
        ),

        "total_cell_records": int(
            precipitation.size
        ),

        "valid_precipitation_records": int(
            precipitation_valid.sum()
        ),

        "missing_precipitation_records": int(
            (~precipitation_valid).sum()
        ),

        "quality_index_valid_records": int(
            np.isfinite(quality).sum()
        ),

        "random_error_valid_records": int(
            np.isfinite(random_error).sum()
        ),

        "liquid_probability_valid_records": int(
            np.isfinite(liquid_probability).sum()
        ),

        "gcc_intersecting_cell_count": int(
            intersecting_cells.sum()
        ),

        "gcc_non_intersecting_cell_count": int(
            (~intersecting_cells).sum()
        ),

        "gcc_overlap_fractions": (
            overlap_fraction.tolist()
        ),

        "rolling_accumulations": {},

        "outputs": {

            "archive": str(ARCHIVE_PATH),

            "metadata": str(METADATA_PATH),

            "audit": str(AUDIT_PATH),
        },

        "quality_threshold_applied": False,

        "spatial_interpolation_performed": False,

        "missing_rainfall_treated_as_zero": False,
    }

    # ---------------------------------------------------------
    # Accumulation statistics
    # ---------------------------------------------------------

    for name, values in rolling_outputs.items():

        audit["rolling_accumulations"][name] = {

            "window_count": int(
                values.shape[0]
            ),

            "valid_cell_windows": int(
                np.isfinite(values).sum()
            ),

            "missing_cell_windows": int(
                np.isnan(values).sum()
            ),

            "minimum_mm": (
                float(np.nanmin(values))
                if np.isfinite(values).any()
                else None
            ),

            "maximum_mm": (
                float(np.nanmax(values))
                if np.isfinite(values).any()
                else None
            ),
        }

    # ---------------------------------------------------------
    # Write JSON files
    # ---------------------------------------------------------

    with METADATA_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
        )

    with AUDIT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            audit,
            file,
            indent=4,
        )

    # =========================================================
    # FINAL SUMMARY
    # =========================================================

    print()
    print("=" * 65)
    print("IMERG PREPROCESSING COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print(
        "Granules:",
        len(files),
    )

    print(
        "Grid shape:",
        precipitation.shape,
    )

    print(
        "Valid precipitation records:",
        int(precipitation_valid.sum()),
    )

    print(
        "GCC-intersecting cells:",
        int(intersecting_cells.sum()),
    )

    print(
        "Time start:",
        timestamp_strings[0],
    )

    print(
        "Time end:",
        final_time_end.isoformat(),
    )

    print()

    for name, values in rolling_outputs.items():

        print(
            f"{name}:",
            "windows =",
            values.shape[0],
            "valid cell windows =",
            int(np.isfinite(values).sum()),
        )

    print()

    print(
        "Feature archive:",
        ARCHIVE_PATH,
    )

    print(
        "Metadata:",
        METADATA_PATH,
    )

    print(
        "Audit:",
        AUDIT_PATH,
    )

    print("=" * 65)


if __name__ == "__main__":
    main()
