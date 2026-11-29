
import json
import math
import unittest

from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
import sys

from unittest.mock import patch
from urllib.error import HTTPError, URLError


SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import weather_client

from weather_client import (
    WeatherAPIError,
    fetch_weather_inputs,
)


class WeatherClientTests(unittest.TestCase):

    def setUp(self):

        self.now = datetime(
            2026,
            10,
            29,
            12,
            0,
            tzinfo=timezone.utc,
        )

        self.payload = {
            "hourly": {
                "time": [
                    "2026-10-29T10:00",
                    "2026-10-29T11:00",
                    "2026-10-29T12:00",
                    "2026-10-29T13:00",
                    "2026-10-29T14:00",
                    "2026-10-29T15:00",
                    "2026-10-29T16:00",
                    "2026-10-29T17:00",
                    "2026-10-29T18:00",
                ],

                "precipitation": [
                    2.0,
                    3.0,
                    1.0,
                    4.0,
                    5.0,
                    0.0,
                    2.0,
                    1.0,
                    0.0,
                ],

                "precipitation_probability": [
                    20,
                    30,
                    10,
                    40,
                    50,
                    10,
                    20,
                    30,
                    10,
                ],
            }
        }

    # ---------------------------------------------------------
    # Test helper
    # ---------------------------------------------------------

    def fetch(self, payload=None):

        response_data = json.dumps(
            self.payload if payload is None else payload
        ).encode("utf-8")

        with patch.object(
            weather_client,
            "urlopen",
            return_value=BytesIO(response_data),
        ):

            return fetch_weather_inputs(
                latitude=13.0827,
                longitude=80.2707,
                prediction_timestamp=self.now.isoformat(),
                timezone_name="UTC",
            )

    # ---------------------------------------------------------
    # Successful response tests
    # ---------------------------------------------------------

    def test_valid_response_returns_observations_and_forecast(self):

        result = self.fetch()

        self.assertEqual(
            len(result["observations"]),
            3,
        )

        self.assertEqual(
            len(result["forecast"]),
            6,
        )

        self.assertEqual(
            result["observations"][0]["rainfall_mm"],
            2.0,
        )

        self.assertEqual(
            result["forecast"][0]["precipitation_mm"],
            4.0,
        )

    def test_provider_metadata_is_preserved(self):

        result = self.fetch()
        metadata = result["metadata"]

        self.assertEqual(
            metadata["provider"],
            "Open-Meteo",
        )

        self.assertEqual(
            metadata["location_id"],
            "chennai_gcc",
        )

        self.assertEqual(
            metadata["timezone"],
            "UTC",
        )

        self.assertTrue(
            metadata["model2_compatible"]
        )

        self.assertEqual(
            metadata["observation_source_type"],
            "weather_model_derived_estimates",
        )

    # ---------------------------------------------------------
    # HTTP and network failure tests
    # ---------------------------------------------------------

    def test_http_error_raises_weather_api_error(self):

        error = HTTPError(
            url="https://api.open-meteo.com",
            code=500,
            msg="Server Error",
            hdrs=None,
            fp=None,
        )

        with patch.object(
            weather_client,
            "urlopen",
            side_effect=error,
        ):

            with self.assertRaises(WeatherAPIError):

                fetch_weather_inputs(
                    13.0827,
                    80.2707,
                    prediction_timestamp=self.now.isoformat(),
                    timezone_name="UTC",
                )

    def test_network_error_raises_weather_api_error(self):

        with patch.object(
            weather_client,
            "urlopen",
            side_effect=URLError("Network unavailable"),
        ):

            with self.assertRaises(WeatherAPIError):

                fetch_weather_inputs(
                    13.0827,
                    80.2707,
                    prediction_timestamp=self.now.isoformat(),
                    timezone_name="UTC",
                )

    def test_timeout_raises_weather_api_error(self):

        with patch.object(
            weather_client,
            "urlopen",
            side_effect=TimeoutError("Request timed out"),
        ):

            with self.assertRaises(WeatherAPIError):

                fetch_weather_inputs(
                    13.0827,
                    80.2707,
                    prediction_timestamp=self.now.isoformat(),
                    timezone_name="UTC",
                )

    # ---------------------------------------------------------
    # Malformed response tests
    # ---------------------------------------------------------

    def test_invalid_json_raises_weather_api_error(self):

        with patch.object(
            weather_client,
            "urlopen",
            return_value=BytesIO(b"{invalid json"),
        ):

            with self.assertRaises(WeatherAPIError):

                fetch_weather_inputs(
                    13.0827,
                    80.2707,
                    prediction_timestamp=self.now.isoformat(),
                    timezone_name="UTC",
                )

    def test_missing_hourly_data_raises_weather_api_error(self):

        with self.assertRaises(WeatherAPIError):
            self.fetch({"daily": {}})

    def test_non_object_json_raises_weather_api_error(self):

        with self.assertRaises(WeatherAPIError):
            self.fetch(["unexpected", "response"])

    def test_missing_hourly_arrays_raise_weather_api_error(self):

        with self.assertRaises(WeatherAPIError):

            self.fetch({
                "hourly": {
                    "time": [],
                    "precipitation": [],
                }
            })

    def test_mismatched_array_lengths_raise_weather_api_error(self):

        with self.assertRaises(WeatherAPIError):

            self.fetch({
                "hourly": {
                    "time": [
                        "2026-10-29T12:00"
                    ],

                    "precipitation": [
                        2.0,
                        3.0,
                    ],

                    "precipitation_probability": [
                        20
                    ],
                }
            })

    # ---------------------------------------------------------
    # Invalid weather value tests
    # ---------------------------------------------------------

    def test_invalid_precipitation_is_counted(self):

        payload = {
            "hourly": {
                "time": [
                    "2026-10-29T12:00"
                ],

                "precipitation": [
                    -5
                ],

                "precipitation_probability": [
                    20
                ],
            }
        }

        result = self.fetch(payload)

        self.assertIsNone(
            result["observations"][0]["rainfall_mm"]
        )

        self.assertEqual(
            result["metadata"]["data_quality"]
            ["invalid_precipitation_values"],
            1,
        )

    def test_invalid_probability_is_counted(self):

        payload = {
            "hourly": {
                "time": [
                    "2026-10-29T13:00"
                ],

                "precipitation": [
                    2.0
                ],

                "precipitation_probability": [
                    150
                ],
            }
        }

        result = self.fetch(payload)

        self.assertIsNone(
            result["forecast"][0]
            ["precipitation_probability_percent"]
        )

        self.assertEqual(
            result["metadata"]["data_quality"]
            ["invalid_probability_values"],
            1,
        )

    def test_invalid_timestamp_is_skipped_and_counted(self):

        payload = {
            "hourly": {
                "time": [
                    "not-a-timestamp"
                ],

                "precipitation": [
                    2.0
                ],

                "precipitation_probability": [
                    20
                ],
            }
        }

        result = self.fetch(payload)

        self.assertEqual(
            result["observations"],
            [],
        )

        self.assertEqual(
            result["forecast"],
            [],
        )

        self.assertEqual(
            result["metadata"]["data_quality"]
            ["invalid_timestamps"],
            1,
        )

    # ---------------------------------------------------------
    # Input validation tests
    # ---------------------------------------------------------

    def test_out_of_range_latitude_is_rejected(self):

        with self.assertRaises(ValueError):

            fetch_weather_inputs(
                95,
                80,
                prediction_timestamp=self.now.isoformat(),
                timezone_name="UTC",
            )

    def test_out_of_range_longitude_is_rejected(self):

        with self.assertRaises(ValueError):

            fetch_weather_inputs(
                13,
                200,
                prediction_timestamp=self.now.isoformat(),
                timezone_name="UTC",
            )

    def test_naive_prediction_timestamp_is_rejected(self):

        with self.assertRaises(ValueError):

            fetch_weather_inputs(
                13,
                80,
                prediction_timestamp="2026-10-29T12:00:00",
                timezone_name="UTC",
            )

    def test_invalid_timezone_is_rejected(self):

        with self.assertRaises(ValueError):

            fetch_weather_inputs(
                13,
                80,
                prediction_timestamp=self.now.isoformat(),
                timezone_name="Invalid/Timezone",
            )

    def test_non_finite_coordinates_are_rejected(self):

        with self.assertRaises(ValueError):

            fetch_weather_inputs(
                math.nan,
                80,
                prediction_timestamp=self.now.isoformat(),
                timezone_name="UTC",
            )

    def test_non_finite_timeout_is_rejected(self):

        with self.assertRaises(ValueError):

            fetch_weather_inputs(
                13,
                80,
                prediction_timestamp=self.now.isoformat(),
                timezone_name="UTC",
                timeout=math.nan,
            )


if __name__ == "__main__":
    unittest.main()
