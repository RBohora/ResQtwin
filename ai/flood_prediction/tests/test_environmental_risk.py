import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from environmental_risk import assess_environmental_risk

class EnvironmentalRiskTests(unittest.TestCase):

    def setUp(self):
        self.now = datetime(
            2026, 10, 29, 12, 0, 0,
            tzinfo=timezone.utc
        )

    # ---------------------------------------------------------
    # Test helpers
    # ---------------------------------------------------------

    def ts(self, hours_offset):
        return (
            self.now + timedelta(hours=hours_offset)
        ).isoformat()

    def observation(self, hours_ago=0, rainfall=4.0):
        return [{
            "timestamp": self.ts(-hours_ago),
            "rainfall_mm": rainfall,
        }]

    def observation_series(self, values_by_hours_ago):
        return [
            {
                "timestamp": self.ts(-hours_ago),
                "rainfall_mm": rainfall,
            }
            for hours_ago, rainfall in values_by_hours_ago
        ]

    def forecast(
        self,
        hours_ahead=3,
        rainfall=5.0,
        probability=60
    ):
        return [{
            "timestamp": self.ts(hours_ahead),
            "precipitation_mm": rainfall,
            "precipitation_probability_percent": probability,
        }]

    def assess(self, observations, forecasts):
        return assess_environmental_risk(
            observations,
            forecasts,
            prediction_timestamp=self.now.isoformat(),
            location_id="test_location",
        )

    # ---------------------------------------------------------
    # Original Model 2 tests
    # ---------------------------------------------------------

    def test_fresh_inputs_produce_score(self):
        result = self.assess(
            self.observation(),
            self.forecast()
        )

        self.assertIsNotNone(
            result["environmental_risk_score"]
        )

        self.assertNotEqual(
            result["risk_category"],
            "unavailable"
        )

    def test_missing_rainfall_returns_unavailable(self):
        result = self.assess(
            [],
            self.forecast()
        )

        self.assertIsNone(
            result["environmental_risk_score"]
        )

        self.assertEqual(
            result["risk_category"],
            "unavailable"
        )

    def test_stale_rainfall_returns_unavailable(self):
        result = self.assess(
            self.observation(hours_ago=8),
            self.forecast()
        )

        self.assertIsNone(
            result["environmental_risk_score"]
        )

        self.assertTrue(result["missing_inputs"])

    def test_extreme_rainfall_is_flagged(self):
        result = self.assess(
            self.observation(rainfall=1412.5),
            self.forecast()
        )

        self.assertTrue(
            any(
                "extreme" in warning.lower()
                for warning in result["warnings"]
            )
        )

    def test_forecast_at_now_is_outside_future_window(self):
        result = self.assess(
            self.observation(),
            self.forecast(hours_ahead=0)
        )

        self.assertIsNone(
            result["environmental_risk_score"]
        )

        self.assertEqual(
            result["risk_category"],
            "unavailable"
        )

    def test_forecast_beyond_horizon_alone_is_unavailable(self):
        result = self.assess(
            self.observation(),
            self.forecast(hours_ahead=12)
        )

        self.assertIsNone(
            result["environmental_risk_score"]
        )

    def test_naive_prediction_timestamp_is_rejected(self):
        with self.assertRaises(ValueError):
            assess_environmental_risk(
                self.observation(),
                self.forecast(),
                prediction_timestamp="2026-10-29T12:00:00",
                location_id="test_location",
            )

    def test_probability_without_precipitation_returns_unavailable(self):
        forecast = [{
            "timestamp": self.ts(3),
            "precipitation_mm": None,
            "precipitation_probability_percent": 80,
        }]

        result = self.assess(
            self.observation(),
            forecast
        )

        self.assertIsNone(
            result["environmental_risk_score"]
        )

        self.assertEqual(
            result["risk_category"],
            "unavailable"
        )

    def test_negative_forecast_precipitation_is_ignored(self):
        forecast = [{
            "timestamp": self.ts(3),
            "precipitation_mm": -5.0,
            "precipitation_probability_percent": 80,
        }]

        result = self.assess(
            self.observation(),
            forecast
        )

        self.assertIsNone(
            result["environmental_risk_score"]
        )

        self.assertEqual(
            result["risk_category"],
            "unavailable"
        )

        self.assertTrue(
            any(
                "Negative forecast precipitation" in warning
                for warning in result["warnings"]
            )
        )

    def test_outside_horizon_does_not_change_score(self):
        baseline = self.assess(
            self.observation(),
            self.forecast(hours_ahead=3)
        )

        forecasts = [
            {
                "timestamp": self.ts(3),
                "precipitation_mm": 5.0,
                "precipitation_probability_percent": 60,
            },
            {
                "timestamp": self.ts(12),
                "precipitation_mm": 100.0,
                "precipitation_probability_percent": 100,
            },
        ]

        result = self.assess(
            self.observation(),
            forecasts
        )

        self.assertEqual(
            result["environmental_risk_score"],
            baseline["environmental_risk_score"]
        )

    # ---------------------------------------------------------
    # Rainfall accumulation tests
    # ---------------------------------------------------------

    def test_three_hour_rainfall_accumulation(self):
        observations = self.observation_series([
            (2, 2.0),
            (1, 3.0),
            (0, 4.0),
        ])

        result = self.assess(
            observations,
            self.forecast()
        )

        accumulation = result[
            "observed_rainfall_accumulation"
        ]["3h"]

        self.assertEqual(
            accumulation["total_mm"],
            9.0
        )

        self.assertEqual(
            accumulation["partial_total_mm"],
            9.0
        )

        self.assertEqual(
            accumulation["valid_observation_count"],
            3
        )

        self.assertEqual(
            accumulation["expected_observation_count"],
            3
        )

        self.assertTrue(accumulation["complete"])

    def test_six_hour_rainfall_accumulation(self):
        observations = self.observation_series([
            (5, 1.0),
            (4, 2.0),
            (3, 3.0),
            (2, 4.0),
            (1, 5.0),
            (0, 6.0),
        ])

        result = self.assess(
            observations,
            self.forecast()
        )

        accumulation = result[
            "observed_rainfall_accumulation"
        ]["6h"]

        self.assertEqual(
            accumulation["total_mm"],
            21.0
        )

        self.assertEqual(
            accumulation["partial_total_mm"],
            21.0
        )

        self.assertEqual(
            accumulation["valid_observation_count"],
            6
        )

        self.assertEqual(
            accumulation["expected_observation_count"],
            6
        )

        self.assertTrue(accumulation["complete"])

    def test_missing_hour_makes_accumulation_incomplete(self):
        observations = self.observation_series([
            (2, 2.0),
            (0, 4.0),
        ])

        result = self.assess(
            observations,
            self.forecast()
        )

        accumulation = result[
            "observed_rainfall_accumulation"
        ]["3h"]

        self.assertIsNone(
            accumulation["total_mm"]
        )

        self.assertEqual(
            accumulation["partial_total_mm"],
            6.0
        )

        self.assertEqual(
            accumulation["valid_observation_count"],
            2
        )

        self.assertEqual(
            accumulation["expected_observation_count"],
            3
        )

        self.assertFalse(accumulation["complete"])

    def test_missing_rainfall_value_makes_accumulation_incomplete(self):
        observations = self.observation_series([
            (2, 2.0),
            (1, None),
            (0, 4.0),
        ])

        result = self.assess(
            observations,
            self.forecast()
        )

        accumulation = result[
            "observed_rainfall_accumulation"
        ]["3h"]

        self.assertIsNone(
            accumulation["total_mm"]
        )

        self.assertEqual(
            accumulation["partial_total_mm"],
            6.0
        )

        self.assertEqual(
            accumulation["valid_observation_count"],
            2
        )

        self.assertEqual(
            accumulation["expected_observation_count"],
            3
        )

        self.assertFalse(accumulation["complete"])

    def test_duplicate_timestamps_are_excluded_from_accumulation(self):
        observations = self.observation_series([
            (2, 2.0),
            (1, 3.0),
            (1, 30.0),
            (0, 4.0),
        ])

        result = self.assess(
            observations,
            self.forecast()
        )

        accumulation = result[
            "observed_rainfall_accumulation"
        ]["3h"]

        self.assertIsNone(
            accumulation["total_mm"]
        )

        self.assertEqual(
            accumulation["partial_total_mm"],
            6.0
        )

        self.assertEqual(
            accumulation["valid_observation_count"],
            2
        )

        self.assertFalse(accumulation["complete"])

        self.assertTrue(
            any(
                "Duplicate" in warning
                for warning in result["warnings"]
            )
        )

    def test_observation_order_does_not_change_accumulation(self):
        observations = self.observation_series([
            (0, 4.0),
            (2, 2.0),
            (1, 3.0),
        ])

        result = self.assess(
            observations,
            self.forecast()
        )

        accumulation = result[
            "observed_rainfall_accumulation"
        ]["3h"]

        self.assertEqual(
            accumulation["total_mm"],
            9.0
        )

        self.assertTrue(accumulation["complete"])

    def test_accumulation_does_not_change_existing_score(self):
        single_observation_result = self.assess(
            self.observation(rainfall=4.0),
            self.forecast()
        )

        accumulated_observations_result = self.assess(
            self.observation_series([
                (2, 2.0),
                (1, 3.0),
                (0, 4.0),
            ]),
            self.forecast()
        )

        self.assertEqual(
            single_observation_result["environmental_risk_score"],
            accumulated_observations_result["environmental_risk_score"]
        )

    # ---------------------------------------------------------
    # Non-finite value validation tests
    # ---------------------------------------------------------

    def test_non_finite_observation_is_ignored(self):
        observations = [{
            "timestamp": self.ts(0),
            "rainfall_mm": float("nan"),
        }]

        result = self.assess(
            observations,
            self.forecast()
        )

        self.assertIsNone(
            result["environmental_risk_score"]
        )

        self.assertEqual(
            result["risk_category"],
            "unavailable"
        )

        self.assertTrue(
            any(
                "invalid" in warning.lower()
                or "non-finite" in warning.lower()
                for warning in result["warnings"]
            )
        )

    def test_infinite_observation_is_ignored(self):
        observations = [{
            "timestamp": self.ts(0),
            "rainfall_mm": float("inf"),
        }]

        result = self.assess(
            observations,
            self.forecast()
        )

        self.assertIsNone(
            result["environmental_risk_score"]
        )

        self.assertEqual(
            result["risk_category"],
            "unavailable"
        )

    def test_non_finite_forecast_precipitation_is_ignored(self):
        forecast = [{
            "timestamp": self.ts(1),
            "precipitation_mm": float("nan"),
            "precipitation_probability_percent": 80,
        }]

        result = self.assess(
            self.observation(),
            forecast
        )

        self.assertIsNone(
            result["environmental_risk_score"]
        )

        self.assertEqual(
            result["risk_category"],
            "unavailable"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
