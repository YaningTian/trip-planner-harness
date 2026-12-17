from datetime import date

import pytest

from app.models.schemas import TravelPreferences
from app.services.date_resolver import DateResolutionError, resolve_conversation_dates


def test_omitted_year_uses_current_year():
    assert resolve_conversation_dates("11.1日去，11.2日回", today=date(2026, 10, 21)) == {
        "departure_date": "2026-11-01", "return_date": "2026-11-02",
    }
    with pytest.raises(DateResolutionError, match="当前年份 2026"):
        resolve_conversation_dates("9月1日去，9月3日回", today=date(2026, 10, 21))


def test_omitted_year_handles_cross_year_and_leap_day():
    assert resolve_conversation_dates("12月31日去，1月2日回", today=date(2026, 10, 21)) == {
        "departure_date": "2026-12-31", "return_date": "2027-01-02",
    }
    with pytest.raises(DateResolutionError, match="2027年2月29日不是有效日期"):
        resolve_conversation_dates("2月29日去", today=date(2027, 3, 1))
    assert resolve_conversation_dates(
        "返程改到1月2日", today=date(2026, 10, 21), departure_anchor=date(2026, 12, 31)
    ) == {"return_date": "2027-01-02"}
    assert resolve_conversation_dates(
        "返回时间改为10月26日", today=date(2026, 10, 21), departure_anchor=date(2026, 10, 25)
    ) == {"return_date": "2026-10-26"}


def test_explicit_past_date_is_not_silently_changed():
    with pytest.raises(DateResolutionError, match="已经过去"):
        resolve_conversation_dates("2025年11月1日去", today=date(2026, 10, 21))


def test_time_preferences_normalize_common_chinese_periods():
    preferences = TravelPreferences(departure_time="上午", return_time="晚上")
    assert preferences.departure_time == "06:00-12:00"
    assert preferences.return_time == "18:00-24:00"
    assert TravelPreferences(departure_time="不限").departure_time == "不限"

