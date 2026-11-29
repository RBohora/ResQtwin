import json
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from ai.flood_prediction.src.satellite_adapter import load_satellite_assessment
from ai.flood_prediction.src.weather_client import fetch_weather_inputs
from ai.flood_prediction.src.environmental_risk import assess_environmental_risk
from ai.flood_prediction.src.fusion import fuse_assessments


ROOT = Path.cwd()
BASE = ROOT / "data" / "processed" / "chennai"

SATELLITE_METADATA = (
    BASE / "sentinel1" / "gcc" / "inference_v0_1_0"
    / "inference_metadata.json"
)

FORECAST_GRID = (
    BASE / "open_meteo_forecast_evidence_v1"
    / "open_meteo_1h_evidence.geojson"
)

OUTPUT_DIR = BASE / "consolidated_forecast_v1"
TIMEZONE = ZoneInfo("Asia/Kolkata")
HORIZONS = (1, 3, 6)


def parse_time(value):
    return datetime.fromisoformat(str(value).replace("Z", "+00:00"))


def get_horizon_evidence(forecast, now, horizon_hours):
    end_time = now + timedelta(hours=horizon_hours)

    records = []
    for item in forecast:
        timestamp = parse_time(item["timestamp"])
        if now < timestamp <= end_time:
            records.append(item)

    return {
        "horizon": f"+{horizon_hours}h",
        "window_start": now.isoformat(),
        "window_end": end_time.isoformat(),
        "hourly_forecast_records": records,
        "record_count": len(records),
        "status": "available" if records else "no_forecast_records",
        "interpretation": (
            "Weather forecast evidence only; precipitation probability "
            "is not flood probability."
        ),
    }


def main():
    now = datetime.now(TIMEZONE)
    timestamp = now.isoformat()

    print("Loading production satellite assessment...")
    satellite = load_satellite_assessment(str(SATELLITE_METADATA))

    print("Loading Chennai forecast grid...")
    grid_data = json.loads(FORECAST_GRID.read_text(encoding="utf-8"))
    features = grid_data.get("features", [])

    if not features:
        raise RuntimeError("Forecast grid contains no features.")

    results = []

    for index, feature in enumerate(features, start=1):
        coordinates = feature["geometry"]["coordinates"]
        longitude, latitude = coordinates[:2]
        location_id = f"chennai_grid_{index:02d}"

        print(
            f"[{index}/{len(features)}] Fetching weather for "
            f"{location_id} ({latitude}, {longitude})..."
        )

        location_result = {
            "location_id": location_id,
            "coordinates": {
                "longitude": longitude,
                "latitude": latitude,
            },
            "forecast_horizons": {},
            "environmental_assessment": None,
            "fusion_assessment": None,
            "errors": [],
        }

        try:
            weather = fetch_weather_inputs(
                latitude=latitude,
                longitude=longitude,
                prediction_timestamp=timestamp,
                location_id=location_id,
                timezone_name="Asia/Kolkata",
            )

            location_result["weather_metadata"] = weather["metadata"]

            for horizon in HORIZONS:
                location_result["forecast_horizons"][f"+{horizon}h"] = (
                    get_horizon_evidence(
                        weather["forecast"], now, horizon
                    )
                )

            environmental = assess_environmental_risk(
                observations=weather["observations"],
                forecast=weather["forecast"],
                prediction_timestamp=timestamp,
                location_id=location_id,
            )

            location_result["environmental_assessment"] = environmental

            location_result["fusion_assessment"] = fuse_assessments(
                satellite_assessment=satellite,
                environmental_assessment=environmental,
                fusion_timestamp=timestamp,
            )

        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            location_result["errors"].append(message)

            # Preserve the satellite evidence even if weather retrieval
            # or environmental assessment fails for this location.
            location_result["fusion_assessment"] = fuse_assessments(
                satellite_assessment=satellite,
                environmental_assessment=None,
                fusion_timestamp=timestamp,
            )

            print(f"  WARNING: {message}")

        results.append(location_result)

    output = {
        "product": "ResQTwin consolidated flood evidence assessment",
        "created_at": timestamp,
        "study_area": "Greater Chennai Corporation",
        "location_count": len(results),
        "horizons": ["+1h", "+3h", "+6h"],
        "satellite_source": {
            "metadata_path": str(SATELLITE_METADATA),
            "model_version": satellite["model_version"],
            "inference_timestamp": satellite["inference_timestamp"],
            "acquisition_timestamp": satellite.get("acquisition_timestamp"),
            "acquisition_timestamp_status": "unknown_not_present_in_source_metadata",
            "freshness_warning": (
                "Existing satellite inference is from 2026-11-04. "
                "It is not a live satellite observation."
            ),
        },
        "fusion_method": (
            "Existing uncertainty-aware fusion function. Satellite and "
            "environmental evidence are preserved separately; scores "
            "are not averaged."
        ),
        "prediction_scope": {
            "satellite": "Existing inundation baseline, not a future satellite forecast.",
            "environmental": (
                "Existing six-hour unvalidated heuristic assessment "
                "using weather-model-derived inputs."
            ),
            "horizon_outputs": (
                "Hourly weather evidence is reported separately at +1h, "
                "+3h and +6h. Independent flood-risk scores for each "
                "horizon are not produced by the current Model 2."
            ),
            "combined_flood_probability": "not_calculated",
            "spatial_alignment": (
                "Satellite raster summary and weather grid points are "
                "retained as separate evidence; pixel-to-grid-cell "
                "alignment is not established."
            ),
        },
        "locations": results,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    filename = (
        "consolidated_flood_assessment_"
        + now.strftime("%Y%m%dT%H%M%S")
        + ".json"
    )
    output_path = OUTPUT_DIR / filename

    # Exclusive creation prevents accidental overwriting.
    with output_path.open("x", encoding="utf-8") as file:
        json.dump(output, file, indent=2, ensure_ascii=False)

    successful = sum(not item["errors"] for item in results)

    print("\n=== CONSOLIDATED ASSESSMENT SUMMARY ===")
    print(f"Grid locations: {len(results)}")
    print(f"Successful locations: {successful}")
    print(f"Locations with errors: {len(results) - successful}")
    print(f"Output: {output_path}")

    print("\n=== ENVIRONMENTAL ASSESSMENT STATUS ===")
    for item in results:
        assessment = item["environmental_assessment"]
        score = (
            assessment.get("environmental_risk_score")
            if assessment else None
        )
        category = (
            assessment.get("risk_category")
            if assessment else "unavailable"
        )
        print(f"{item['location_id']}: score={score}, category={category}")


if __name__ == "__main__":
    main()
