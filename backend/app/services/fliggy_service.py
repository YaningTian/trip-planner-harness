"""Safe adapter for the official FlyAI CLI.

The CLI is the documented integration boundary. It is installed locally with an
exact lockfile, invoked without a shell, and receives the key only in its child
environment.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from ..config import get_settings
from ..models.schemas import IntercityOption, TravelProduct, TravelRecommendationRequest


class FliggyServiceError(RuntimeError):
    def __init__(self, message: str, code: str = "FLIGGY_FAILED", retryable: bool = True) -> None:
        super().__init__(message)
        self.code = code
        self.retryable = retryable


def _first(item: dict[str, Any], *keys: str, default: Any = "") -> Any:
    for key in keys:
        value = item.get(key)
        if value not in (None, "", [], {}):
            return value
    return default


def _number(value: Any) -> float | None:
    if value in (None, "", "--"):
        return None
    if isinstance(value, dict):
        value = _first(value, "amount", "value", "price", default=None)
    try:
        return max(0.0, float(str(value).replace("¥", "").replace("￥", "").replace(",", "").strip()))
    except (TypeError, ValueError):
        return None


def _integer(value: Any) -> int | None:
    number = _number(value)
    return int(number) if number is not None else None


def _https(value: Any) -> str | None:
    text = str(value or "").strip()
    return text if text.lower().startswith("https://") else None


def _walk_lists(value: Any) -> Iterable[list[Any]]:
    if isinstance(value, list):
        yield value
        for entry in value:
            yield from _walk_lists(entry)
    elif isinstance(value, dict):
        for entry in value.values():
            yield from _walk_lists(entry)


def _result_items(payload: Any) -> list[dict[str, Any]]:
    """Find the most likely record list across CLI response versions."""
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)][:10]
    if not isinstance(payload, dict):
        return []
    for key in ("items", "results", "list", "dataList", "resultList", "products", "flights", "trains", "hotels", "pois"):
        value = payload.get(key)
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)][:10]
        if isinstance(value, dict):
            nested = _result_items(value)
            if nested:
                return nested
    candidates = [items for items in _walk_lists(payload) if items and all(isinstance(item, dict) for item in items)]
    return max(candidates, key=len)[:10] if candidates else []


def _journey_segments(item: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return the first usable journey and its ordered transport segments.

    Recent FlyAI train/flight responses keep the product fields (price and
    jumpUrl) on the item, while stations, airports and transport numbers live
    under ``journeys[].segments[]``. Older responses expose those fields on the
    item itself, so an empty result here intentionally falls back to the legacy
    parser below.
    """
    journeys = item.get("journeys")
    if not isinstance(journeys, list):
        return {}, []
    for journey in journeys:
        if not isinstance(journey, dict):
            continue
        segments = journey.get("segments")
        if isinstance(segments, list):
            usable = [segment for segment in segments if isinstance(segment, dict)]
            if usable:
                return journey, usable
    return {}, []


def _unique_text(values: Iterable[Any]) -> str:
    result: list[str] = []
    for value in values:
        text = str(value or "").strip()
        if text and text not in result:
            result.append(text)
    return "/".join(result)


class FliggyService:
    def __init__(self) -> None:
        settings = get_settings()
        self.api_key = settings.flyai_api_key
        self.cli_path = Path(settings.flyai_cli_path)
        self.timeout = settings.flyai_timeout_seconds
        self.max_output = settings.flyai_max_output_bytes
        self._semaphore = threading.BoundedSemaphore(max(1, settings.flyai_max_concurrency))

    def _command(self, command: str, parameters: dict[str, Any]) -> list[str]:
        args = [str(self.cli_path), command]
        for key, value in parameters.items():
            if value in (None, "", [], False):
                continue
            if isinstance(value, bool):
                value = "true" if value else "false"
            elif isinstance(value, list):
                value = ",".join(map(str, value))
            args.extend([f"--{key}", str(value)])
        return args

    def _run(self, command: str, parameters: dict[str, Any]) -> Any:
        if not self.api_key:
            raise FliggyServiceError("未配置 FLYAI_API_KEY。", "FLIGGY_NOT_CONFIGURED", False)
        if not self.cli_path.is_file():
            raise FliggyServiceError("未安装项目本地 FlyAI CLI，请在 backend/flyai 执行 npm ci。", "FLIGGY_CLI_MISSING", False)
        child_env = os.environ.copy()
        child_env["FLYAI_API_KEY"] = self.api_key
        # Node's built-in fetch does not consume HTTP(S)_PROXY unless environment
        # proxy support is explicitly enabled. Keep direct-connect deployments
        # unchanged while making locally configured proxies effective for FlyAI.
        if any(child_env.get(name) for name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy")):
            child_env["NODE_USE_ENV_PROXY"] = "1"
        args = self._command(command, parameters)
        for attempt in range(2):
            try:
                with self._semaphore:
                    result = subprocess.run(args, env=child_env, shell=False, capture_output=True, timeout=self.timeout, check=False)
            except subprocess.TimeoutExpired as exc:
                if attempt == 0:
                    time.sleep(0.35)
                    continue
                raise FliggyServiceError("飞猪搜索超时，请稍后重试。", "FLIGGY_TIMEOUT") from exc
            if len(result.stdout) > self.max_output or len(result.stderr) > self.max_output:
                raise FliggyServiceError("飞猪响应超过安全大小限制。", "FLIGGY_RESPONSE_TOO_LARGE", False)
            stdout = result.stdout.decode("utf-8", errors="replace").strip()
            stderr = result.stderr.decode("utf-8", errors="replace").strip()
            if result.returncode == 0:
                try:
                    return json.loads(stdout)
                except json.JSONDecodeError as exc:
                    raise FliggyServiceError("飞猪返回了无法解析的数据。", "FLIGGY_INVALID_RESPONSE", False) from exc
            lowered = f"{stdout}\n{stderr}".lower()
            if any(token in lowered for token in ("401", "403", "invalid api", "unauthorized", "authentication")):
                raise FliggyServiceError("飞猪 API Key 无效或没有相应权限。", "FLIGGY_AUTH_FAILED", False)
            if any(token in lowered for token in ("429", "quota", "rate limit", "451", "risk control")):
                if attempt == 0:
                    time.sleep(0.35)
                    continue
                raise FliggyServiceError("飞猪接口限流或额度已用尽，请稍后重试。", "FLIGGY_RATE_LIMITED")
            if any(token in lowered for token in (
                "eai_again", "enotfound", "econnrefused", "enetunreach",
                "ehostunreach", "etimedout", "fetch failed",
            )):
                if attempt == 0:
                    time.sleep(0.35)
                    continue
                raise FliggyServiceError(
                    "无法连接飞猪服务，请检查 DNS、HTTP/HTTPS 代理及网络访问权限。",
                    "FLIGGY_NETWORK_ERROR",
                )
            if attempt == 0:
                time.sleep(0.35)
                continue
            raise FliggyServiceError("飞猪搜索暂时不可用，请稍后重试。")
        raise FliggyServiceError("飞猪搜索暂时不可用，请稍后重试。")

    @staticmethod
    def _intercity(
        item: dict[str, Any], mode: str, index: int, *, direction: str = "outbound", travel_date: str = ""
    ) -> IntercityOption | None:
        journey, segments = _journey_segments(item)
        first_segment = segments[0] if segments else {}
        last_segment = segments[-1] if segments else {}
        origin_hub = str(_first(
            item, "originHub", "departureAirport", "depAirportName", "departureStation", "fromStation", "originName",
            default=_first(
                first_segment, "depStationName", "departureStation", "fromStation",
                "depAirportName", "departureAirportName", "originName",
            ),
        )).strip()
        destination_hub = str(_first(
            item, "destinationHub", "arrivalAirport", "arrAirportName", "arrivalStation", "toStation", "destinationName",
            default=_first(
                last_segment, "arrStationName", "arrivalStation", "toStation",
                "arrAirportName", "arrivalAirportName", "destinationName",
            ),
        )).strip()
        if not origin_hub or not destination_hub:
            return None
        segment_numbers = [
            _first(segment, "marketingTransportNo", "flightNo", "trainNo", "transportNo", "number")
            for segment in segments
        ]
        number = str(_first(
            item, "flightNo", "trainNo", "transportNo", "number",
            default=_unique_text(segment_numbers),
        )).strip()
        duration = _integer(_first(
            item, "durationMinutes", "totalDurationMinutes", "totalDuration",
            default=_first(journey, "durationMinutes", "totalDurationMinutes", "totalDuration", default=None),
        ))
        if duration is None:
            hours = _number(_first(item, "durationHour", "totalDurationHour", default=None))
            duration = int(hours * 60) if hours is not None else None
        transfers = _integer(_first(
            item, "transfers", "transferCount", "stopCount",
            default=_first(journey, "transfers", "transferCount", "stopCount", default=None),
        ))
        if transfers is None:
            transfers = max(0, len(segments) - 1)
        carriers = [
            _first(
                segment, "carrier", "airlineName", "marketingAirlineName",
                "railwayName", "marketingTransportName",
            )
            for segment in segments
        ]
        return IntercityOption(
            id=str(_first(item, "id", "itemId", "productId", default=f"{mode}-{index}-{number}")),
            mode=mode, number=number,
            carrier=str(_first(item, "carrier", "airlineName", "railwayName", default=_unique_text(carriers))),
            origin_hub=origin_hub, destination_hub=destination_hub,
            departure_time=str(_first(
                item, "departureTime", "depTime", "startTime",
                default=_first(first_segment, "depDateTime", "departureTime", "depTime", "startTime"),
            )),
            arrival_time=str(_first(
                item, "arrivalTime", "arrTime", "endTime",
                default=_first(last_segment, "arrDateTime", "arrivalTime", "arrTime", "endTime"),
            )),
            duration_minutes=duration, transfers=transfers,
            price=_number(_first(item, "price", "lowestPrice", "salePrice", "amount", default=None)),
            currency=str(_first(item, "currency", "currencyCode", default="CNY")),
            jump_url=_https(_first(item, "jumpUrl", "bookingUrl", "detailUrl", "url")),
            direction=direction,
            travel_date=travel_date,
        )

    @staticmethod
    def _product(item: dict[str, Any], category: str, city: str, index: int) -> TravelProduct | None:
        name = str(_first(item, "name", "title", "hotelName", "poiName", "productName"))
        if not name:
            return None
        rating = _number(_first(item, "rating", "rate", "score", "commentScore", default=None))
        return TravelProduct(
            id=str(_first(item, "id", "itemId", "productId", "hotelId", "poiId", default=f"{category}-{index}")),
            category=category, name=name, city=city,
            address=str(_first(item, "address", "hotelAddress", "poiAddress")),
            price=_number(_first(item, "price", "lowestPrice", "salePrice", "amount", default=None)),
            currency=str(_first(item, "currency", "currencyCode", default="CNY")), rating=rating,
            image_url=_https(_first(item, "imageUrl", "image", "picture", "picUrl")),
            jump_url=_https(_first(item, "jumpUrl", "bookingUrl", "detailUrl", "url")),
            updated_at=datetime.now(timezone.utc).isoformat(),
        )

    def search_intercity(
        self, request: TravelRecommendationRequest, mode: str, direction: str = "outbound"
    ) -> list[IntercityOption]:
        command = "search-flight" if mode == "flight" else "search-train"
        returning = direction == "return"
        travel_date = request.return_date if returning else request.departure_date
        origin = request.destination if returning else (request.origin.city or request.origin.text)
        destination = (request.origin.city or request.origin.text) if returning else request.destination
        params: dict[str, Any] = {
            "origin": origin,
            "destination": destination,
            "dep-date": travel_date,
            "journey-type": 1 if request.preferences.direct_only else None,
            "seat-class-name": request.preferences.cabin_or_seat,
            "max-price": request.preferences.budget,
            "sort-type": 2,
        }
        preferred_time = request.preferences.return_time if returning else request.preferences.departure_time
        if preferred_time and preferred_time != "不限" and "-" in preferred_time:
            start, end = preferred_time.split("-", 1)
            params["dep-hour-start"] = start.strip().split(":", 1)[0]
            params["dep-hour-end"] = end.strip().split(":", 1)[0]
        payload = self._run(command, params)
        return [
            option for index, item in enumerate(_result_items(payload))
            if (option := self._intercity(item, mode, index, direction=direction, travel_date=travel_date or ""))
        ]

    def search_hotels(self, request: TravelRecommendationRequest) -> list[TravelProduct]:
        payload = self._run("search-hotel", {
            "dest-name": request.destination, "check-in-date": request.departure_date,
            "check-out-date": request.return_date, "hotel-stars": request.preferences.hotel_stars,
            "hotel-types": request.preferences.accommodation, "max-price": request.preferences.budget,
            "sort": "rate_desc",
        })
        return [product for index, item in enumerate(_result_items(payload)) if (product := self._product(item, "hotel", request.destination, index))]

    def search_attractions(self, request: TravelRecommendationRequest) -> list[TravelProduct]:
        payload = self._run("search-poi", {"city-name": request.destination, "keyword": " ".join(request.preferences.interests)})
        return [product for index, item in enumerate(_result_items(payload)) if (product := self._product(item, "attraction", request.destination, index))]

    def search_products(self, request: TravelRecommendationRequest) -> list[TravelProduct]:
        interests = "、".join(request.preferences.interests) or "旅行"
        payload = self._run("keyword-search", {"query": f"{request.destination} {interests} 门票 一日游 旅行商品"})
        return [product for index, item in enumerate(_result_items(payload)) if (product := self._product(item, "product", request.destination, index))]


_fliggy_service: FliggyService | None = None


def get_fliggy_service() -> FliggyService:
    global _fliggy_service
    if _fliggy_service is None:
        _fliggy_service = FliggyService()
    return _fliggy_service
