import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from domain_age import age_days  # noqa: E402

REF = datetime(2026, 12, 11, tzinfo=timezone.utc)


def test_age_in_days_from_rdap_dates():
    assert round(age_days("2026-12-01T00:00:00Z", REF)) == 10
    assert round(age_days("2026-08-12T04:06:22.0Z", REF)) == 121


def test_missing_or_bad_dates_give_none():
    assert age_days(None, REF) is None
    assert age_days("not a date", REF) is None


def test_future_dates_are_clamped_to_zero():
    assert age_days("2027-01-01T00:00:00Z", REF) == 0
