"""Deterministic Chinese month/day resolution for conversational requests."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime
from zoneinfo import ZoneInfo


class DateResolutionError(ValueError):
    pass


@dataclass(frozen=True)
class DateMention:
    year: int | None
    month: int
    day: int
    marker: str


DATE_PATTERN = re.compile(
    r"(?<!\d)(?:(?P<year>\d{4})\s*[年./-]\s*)?"
    r"(?P<month>\d{1,2})\s*(?:月|[./-])\s*(?P<day>\d{1,2})\s*日?"
)


def china_today() -> date:
    return datetime.now(ZoneInfo("Asia/Shanghai")).date()


def _mentions(text: str) -> list[DateMention]:
    found: list[DateMention] = []
    for match in DATE_PATTERN.finditer(text):
        before = text[max(0, match.start() - 10):match.start()]
        after = text[match.end():min(len(text), match.end() + 5)]
        marker = ""
        if re.search(r"回|返", after):
            marker = "return"
        elif re.search(r"去|出发|启程", after):
            marker = "outbound"
        elif re.search(r"回程|返程|返回|回来", before):
            marker = "return"
        elif re.search(r"去程|出发", before):
            marker = "outbound"
        found.append(DateMention(
            year=int(match.group("year")) if match.group("year") else None,
            month=int(match.group("month")), day=int(match.group("day")), marker=marker,
        ))
    return found


def _resolve(mention: DateMention, anchor: date, *, role: str) -> date:
    if mention.year is None:
        try:
            value = date(anchor.year, mention.month, mention.day)
        except ValueError as exc:
            raise DateResolutionError(
                f"{anchor.year}年{mention.month}月{mention.day}日不是有效日期"
            ) from exc
        # A return month/day may naturally cross New Year relative to an
        # already resolved departure. An outbound date never silently rolls
        # into the next year: omitted years mean the current China year.
        if role == "return" and value < anchor:
            try:
                return date(anchor.year + 1, mention.month, mention.day)
            except ValueError as exc:
                raise DateResolutionError(
                    f"{anchor.year + 1}年{mention.month}月{mention.day}日不是有效日期"
                ) from exc
        if value < anchor:
            raise DateResolutionError(
                f"出发日期 {value.isoformat()} 已经过去；未写年份时默认按当前年份 {anchor.year} 解析"
            )
        return value
    try:
        value = date(mention.year, mention.month, mention.day)
    except ValueError as exc:
        raise DateResolutionError(f"{mention.year}年{mention.month}月{mention.day}日不是有效日期") from exc
    if value < anchor:
        label = "返程" if role == "return" else "出发"
        raise DateResolutionError(f"{label}日期 {value.isoformat()} 已经过去，请提供今天或未来的日期")
    return value


def resolve_conversation_dates(
    text: str, *, today: date | None = None, departure_anchor: date | None = None
) -> dict[str, str]:
    """Resolve up to two explicit date mentions, preserving explicit years.

    An omitted year means the current China year. A return month/day is
    anchored at the resolved departure date, so Dec 31 -> Jan 2 crosses the
    year; an already-past outbound month/day is rejected instead of silently
    changing the user's year.
    """
    mentions = _mentions(text)
    if not mentions:
        return {}
    base = today or china_today()
    if len(mentions) == 1 and mentions[0].marker == "return":
        returning = _resolve(mentions[0], departure_anchor or base, role="return")
        return {"return_date": returning.isoformat()}
    outbound = next((item for item in mentions if item.marker == "outbound"), mentions[0])
    remaining = [item for item in mentions if item is not outbound]
    returning = next((item for item in remaining if item.marker == "return"), remaining[0] if remaining else None)
    departure = _resolve(outbound, base, role="outbound")
    result = {"departure_date": departure.isoformat()}
    if returning:
        result["return_date"] = _resolve(returning, departure, role="return").isoformat()
    return result
