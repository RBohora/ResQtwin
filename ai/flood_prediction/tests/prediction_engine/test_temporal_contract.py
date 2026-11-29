
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from src.prediction_engine.validators import validate_rainfall_evidence


class TestTemporalContract(unittest.TestCase):
    def setUp(self):
        self.issue = datetime(2026, 11, 19, 12, 0, tzinfo=timezone.utc)

    def evidence(self, **overrides):
        values = {
            "raster_path": "synthetic.tif",
            "source_id": "synthetic-test",
            "units": "mm/hr",
            "temporal_semantics": "instantaneous_rate",
            "issue_time": self.issue,
            "valid_time": self.issue + timedelta(hours=1),
            "valid_start_time": None,
            "is_forecast": True,
        }
        values.update(overrides)
        return SimpleNamespace(**values)

    def test_valid_instantaneous_rate(self):
        validate_rainfall_evidence(self.evidence(), self.issue)

    def test_instantaneous_rate_rejects_interval_start(self):
        item = self.evidence(valid_start_time=self.issue)
        with self.assertRaises(ValueError):
            validate_rainfall_evidence(item, self.issue)

    def test_accumulation_requires_start_time(self):
        item = self.evidence(
            units="mm",
            temporal_semantics="interval_accumulation",
        )
        with self.assertRaises((ValueError, TypeError)):
            validate_rainfall_evidence(item, self.issue)

    def test_valid_accumulation_interval(self):
        item = self.evidence(
            units="mm",
            temporal_semantics="interval_accumulation",
            valid_start_time=self.issue,
        )
        validate_rainfall_evidence(item, self.issue)

    def test_reversed_accumulation_interval_rejected(self):
        item = self.evidence(
            units="mm",
            temporal_semantics="interval_accumulation",
            valid_start_time=self.issue + timedelta(hours=2),
        )
        with self.assertRaises(ValueError):
            validate_rainfall_evidence(item, self.issue)

    def test_naive_interval_start_rejected(self):
        item = self.evidence(
            units="mm",
            temporal_semantics="interval_accumulation",
            valid_start_time=datetime(2026, 11, 19, 12, 0),
        )
        with self.assertRaises((ValueError, TypeError)):
            validate_rainfall_evidence(item, self.issue)


if __name__ == "__main__":
    unittest.main()
