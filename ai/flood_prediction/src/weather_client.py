
"""Open-Meteo weather ingestion adapter for ResQTwin."""

import json
import math
from datetime import datetime, timedelta, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo


API_URL = "https://api.open-meteo.com/v1/forecast"
DEFAULT_TIMEZONE = "Asia/Kolkata"
DEFAULT_TIMEOUT_SECONDS = 20


class WeatherAPIError(RuntimeError):
    """Raised when weather data cannot be retrieved or validated."""


def fetch_weather_inputs(
    latitude,
    longitude,
    prediction_timestamp=None,
    location_id="chennai_gcc",
    timezone_name=DEFAULT_TIMEZONE,
    timeout=DEFAULT_TIMEOUT_SECONDS,
):
    """Fetch weather data and normalize it for Model 2.

    Recent precipitation values are weather-model-derived estimates,
    not verified rain-gauge observations.

    Returns:
        {
            "observations": [...],
            "forecast": [...],
            "metadata": {...}
        }
    """

    # ---------------------------------------------------------
    # Validate inputs
    # ---------------------------------------------------------

    try:
        latitude = float(latitude)
        longitude = float(longitude)
        timeout = float(timeout)
        local_timezone = ZoneInfo(timezone_name)

    except (TypeError, ValueError, KeyError) as exc:
        raise ValueError(
            "Invalid coordinates, timeout, or timezone."
        ) from exc

    if not math.isfinite(latitude) or not -90 <= latitude <= 90:
        raise ValueError("Latitude must be between -90 and 90.")

    if not math.isfinite(longitude) or not -180 <= longitude <= 180:
        raise ValueError("Longitude must be between -180 and 180.")

    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Timeout must be positive and finite.")

    # ---------------------------------------------------------
    # Resolve prediction timestamp
    # ---------------------------------------------------------

    if prediction_timestamp is None:
        now = datetime.now(local_timezone)

    else:
        try:
            now = datetime.fromisoformat(
                str(prediction_timestamp).replace("Z", "+00:00")
            )

        except ValueError as exc:
            raise ValueError(
                "Invalid prediction timestamp."
            ) from exc

        if now.tzinfo is None:
            raise ValueError(
                "Prediction timestamp must include a timezone."
            )

        now = now.astimezone(local_timezone)

    # ---------------------------------------------------------
    # Build Open-Meteo request
    # ---------------------------------------------------------

    parameters = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": "precipitation,precipitation_probability",
        "past_hours": 6,
        "forecast_hours": 12,
        "timezone": timezone_name,
    }

    url = f"{API_URL}?{urlencode(parameters)}"

    request = Request(
        url,
        headers={"User-Agent": "ResQTwin/1.0"},
    )

    retrieved_at = datetime.now(timezone.utc)

    # ---------------------------------------------------------
    # Retrieve weather data
    # ---------------------------------------------------------

    try:
        with urlopen(request, timeout=timeout) as response:
            payload = json.loads(
                response.read().decode("utf-8")
            )

    except HTTPError as exc:
        raise WeatherAPIError(
            f"Open-Meteo returned HTTP {exc.code}."
        ) from exc

    except (URLError, TimeoutError, OSError) as exc:
        raise WeatherAPIError(
            f"Unable to retrieve weather data: {exc}"
        ) from exc

    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise WeatherAPIError(
            "Open-Meteo returned an invalid JSON response."
        ) from exc

    # ---------------------------------------------------------
    # Validate response structure
    # ---------------------------------------------------------

    if not isinstance(payload, dict):
        raise WeatherAPIError(
            "Open-Meteo returned an invalid response structure."
        )

    hourly = payload.get("hourly")

    if not isinstance(hourly, dict):
        raise WeatherAPIError(
            "Response does not contain hourly weather data."
        )

    times = hourly.get("time")
    precipitation_values = hourly.get("precipitation")
    probability_values = hourly.get("precipitation_probability")

    if not all(
        isinstance(values, list)
        for values in (
            times,
            precipitation_values,
            probability_values,
        )
    ):
        raise WeatherAPIError(
            "Hourly weather arrays are missing or invalid."
        )

    if not (
        len(times)
        == len(precipitation_values)
        == len(probability_values)
    ):
        raise WeatherAPIError(
            "Hourly weather arrays have different lengths."
        )

    # ---------------------------------------------------------
    # Normalize observations and forecast
    # ---------------------------------------------------------

    observations = []
    forecast = []

    horizon_end = now + timedelta(hours=6)

    data_quality = {
        "records_received": len(times),
        "invalid_timestamps": 0,
        "invalid_precipitation_values": 0,
        "invalid_probability_values": 0,
        "missing_precipitation_values": 0,
        "missing_probability_values": 0,
        "incomplete_current_hour_records": 0,
    }

    for timestamp, precipitation, probability in zip(
        times,
        precipitation_values,
        probability_values,
    ):

        # Parse timestamp
        try:
            parsed_timestamp = datetime.fromisoformat(timestamp)

            if parsed_timestamp.tzinfo is None:
                parsed_timestamp = parsed_timestamp.replace(
                    tzinfo=local_timezone
                )

            parsed_timestamp = parsed_timestamp.astimezone(
                local_timezone
            )

        except (TypeError, ValueError):
            data_quality["invalid_timestamps"] += 1
            continue

        # Validate precipitation
        if precipitation is None:
            data_quality["missing_precipitation_values"] += 1

        else:
            try:
                precipitation = float(precipitation)

            except (TypeError, ValueError):
                precipitation = None
                data_quality["invalid_precipitation_values"] += 1

            if precipitation is not None and (
                not math.isfinite(precipitation)
                or precipitation < 0
            ):
                precipitation = None
                data_quality["invalid_precipitation_values"] += 1

        # Validate precipitation probability
        if probability is None:
            data_quality["missing_probability_values"] += 1

        else:
            try:
                probability = float(probability)

            except (TypeError, ValueError):
                probability = None
                data_quality["invalid_probability_values"] += 1

            if probability is not None and (
                not math.isfinite(probability)
                or not 0 <= probability <= 100
            ):
                probability = None
                data_quality["invalid_probability_values"] += 1

        # Separate historical observations from future forecasts
        if parsed_timestamp <= now:

            observations.append({
                "timestamp": parsed_timestamp.isoformat(),
                "rainfall_mm": precipitation,
            })

        elif parsed_timestamp <= horizon_end:

            forecast.append({
                "timestamp": parsed_timestamp.isoformat(),
                "precipitation_mm": precipitation,
                "precipitation_probability_percent": probability,
            })

    # ---------------------------------------------------------
    # Return normalized data and provenance metadata
    # ---------------------------------------------------------

    return {
        "observations": observations,
        "forecast": forecast,

        "metadata": {
            "provider": "Open-Meteo",
            "endpoint": API_URL,
            "location_id": location_id,
            "latitude": latitude,
            "longitude": longitude,
            "timezone": timezone_name,
            "retrieved_at": retrieved_at.isoformat(),
            "prediction_timestamp": now.isoformat(),

            "observation_source_type": (
                "weather_model_derived_estimates"
            ),

            "forecast_source_type": (
                "weather_model_forecasts"
            ),

            "observation_note": (
                "Past hourly precipitation estimates are not verified "
                "rain-gauge measurements."
            ),

            "units": {
                "precipitation": "mm",
                "precipitation_probability": "%",
            },

            "model2_compatible": True,
            "data_quality": data_quality,
        },
    }
