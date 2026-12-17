"""Deterministic door-to-door recommendation orchestration."""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, as_completed, wait
from dataclasses import dataclass
from datetime import datetime, timezone
import threading
import time
from typing import Any, Callable

from ..config import get_settings
from ..models.schemas import (
    IntercityOption, Location, RouteLeg, TravelProduct, TravelRecommendationCard,
    TravelRecommendationRequest, TravelRecommendationResponse,
)
from .amap_service import AmapService, AmapServicePool, get_amap_route_pool, get_amap_service
from .fliggy_service import FliggyService, FliggyServiceError, get_fliggy_service


class TravelRecommendationError(RuntimeError):
    def __init__(self, message: str, code: str = "TRAVEL_RECOMMENDATION_FAILED") -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class _CardChoice:
    strategy: str
    option: IntercityOption
    return_option: IntercityOption | None
    hotel: TravelProduct | None


class TravelRecommendationService:
    def __init__(
        self, fliggy: FliggyService | None = None, amap: AmapService | None = None,
        amap_pool: AmapServicePool | None = None,
    ) -> None:
        self.fliggy = fliggy or get_fliggy_service()
        self.amap = amap or get_amap_service()
        self.amap_pool = amap_pool or (AmapServicePool([self.amap]) if amap is not None else get_amap_route_pool())
        settings = get_settings()
        self.route_stage_timeout = max(1.0, float(settings.amap_route_stage_timeout_seconds))
        self.route_concurrency = max(1, min(int(settings.amap_route_max_concurrency), 4))

    def _amap_call(self, method: str, *args: Any, **kwargs: Any) -> Any:
        return self.amap_pool.call(method, *args, **kwargs)

    @staticmethod
    def _detailed_origin(request: TravelRecommendationRequest) -> str | None:
        origin = request.origin
        if origin.longitude is not None and origin.latitude is not None:
            return origin.text or None
        text = origin.text.strip()
        city = origin.city.strip()
        return text if text and (not city or text.rstrip("市") != city.rstrip("市")) else None

    @staticmethod
    def _route_leg(
        origin: str, destination: str, route_type: str, data: dict[str, Any],
        origin_location: Location | None = None, destination_location: Location | None = None,
    ) -> RouteLeg:
        return RouteLeg(
            origin=origin, destination=destination, mode=route_type,
            origin_location=origin_location, destination_location=destination_location,
            distance_meters=float(data.get("distance") or 0),
            duration_minutes=max(0, round(float(data.get("duration") or 0) / 60)),
            transfers=int(data.get("transfers") or 0),
            walking_distance_meters=float(data.get("walking_distance") or 0),
            description=str(data.get("description") or ""), steps=list(data.get("steps") or []),
        )

    def _route(
        self, origin: str, destination: str, city: str, route_type: str = "transit",
        coordinate_cache: dict[tuple[str, str], Location | None] | None = None,
        coordinate_lock: threading.Lock | None = None,
    ) -> RouteLeg:
        data = self._amap_call("plan_route", origin, destination, city, city, route_type)
        cache = coordinate_cache if coordinate_cache is not None else {}
        lock = coordinate_lock or threading.Lock()

        def coordinates(address: str) -> Location | None:
            key = (address, city)
            with lock:
                if key in cache:
                    return cache[key]
            try:
                value = self._amap_call("geocode", address, city)
            except Exception:
                value = None
            with lock:
                cache.setdefault(key, value)
                return cache[key]

        return self._route_leg(
            origin, destination, route_type, data,
            origin_location=coordinates(origin), destination_location=coordinates(destination),
        )

    def _resolve_place(self, name: str, city: str, cache: dict[tuple[str, str], str | None]) -> str | None:
        key = (name, city)
        if key in cache:
            return cache[key]
        try:
            cache[key] = self._amap_call("resolve_place", name, city)
        except Exception:
            cache[key] = None
        return cache[key]

    @staticmethod
    def _pick_intercity(options: list[IntercityOption], strategy: str, used: set[str]) -> IntercityOption:
        if strategy == "budget":
            ranked = sorted(options, key=lambda item: (item.price is None, item.price or float("inf"), item.duration_minutes or 10**9, item.mode, item.number, item.id))
        elif strategy == "fast":
            ranked = sorted(options, key=lambda item: (item.duration_minutes is None, item.duration_minutes or 10**9, item.transfers, item.price is None, item.price or 10**9, item.mode, item.number, item.id))
        else:
            ranked = sorted(options, key=lambda item: (item.transfers, item.price is None, item.price or 10**9, item.duration_minutes or 10**9, item.mode, item.number, item.id))
        return next((item for item in ranked if item.id not in used), ranked[0])

    @staticmethod
    def _pick_hotel(hotels: list[TravelProduct], strategy: str) -> TravelProduct | None:
        if not hotels:
            return None
        if strategy == "budget":
            return min(hotels, key=lambda item: (item.price is None, item.price or float("inf"), -(item.rating or 0), item.id))
        return max(hotels, key=lambda item: (item.rating or 0, -(item.price or 10**9), item.id))

    @staticmethod
    def _nights(request: TravelRecommendationRequest) -> int:
        if not request.return_date:
            return 0
        start = datetime.strptime(request.departure_date, "%Y-%m-%d").date()
        end = datetime.strptime(request.return_date, "%Y-%m-%d").date()
        return max(0, (end - start).days)

    def _run_bounded(
        self, jobs: dict[Any, Callable[[], Any]], deadline: float,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> tuple[dict[Any, Any], set[Any], bool]:
        """Run independent jobs without waiting past the shared stage deadline."""
        if not jobs:
            return {}, set(), False
        if deadline <= time.monotonic():
            return {}, set(jobs), True
        executor = ThreadPoolExecutor(max_workers=self.route_concurrency)
        pending: dict[Future[Any], Any] = {
            executor.submit(job): key for key, job in jobs.items()
        }
        results: dict[Any, Any] = {}
        failed: set[Any] = set()
        total = len(pending)
        timed_out = False
        try:
            while pending:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    timed_out = True
                    break
                done, _ = wait(pending, timeout=remaining, return_when=FIRST_COMPLETED)
                if not done:
                    timed_out = True
                    break
                for future in done:
                    key = pending.pop(future)
                    try:
                        results[key] = future.result()
                    except Exception:
                        failed.add(key)
                if on_progress:
                    on_progress(total - len(pending), total)
        finally:
            for future in pending:
                future.cancel()
            failed.update(pending.values())
            executor.shutdown(wait=False, cancel_futures=True)
        return results, failed, timed_out

    @staticmethod
    def _route_key(origin: str, destination: str, city: str) -> tuple[str, str, str, str]:
        return origin, destination, city, "transit"

    def _build_card(
        self, choice: _CardChoice, request: TravelRecommendationRequest,
        hotels: list[TravelProduct], attractions: list[TravelProduct], products: list[TravelProduct],
        place_cache: dict[tuple[str, str], str | None],
        route_cache: dict[tuple[str, str, str, str], RouteLeg],
    ) -> TravelRecommendationCard:
        strategy, option, return_option, hotel = (
            choice.strategy, choice.option, choice.return_option, choice.hotel
        )
        warnings: list[str] = []
        first_mile = last_mile = return_first_mile = return_last_mile = None
        origin_address = self._detailed_origin(request)
        origin_city = request.origin.city or request.origin.text
        origin_hub = place_cache.get((option.origin_hub, origin_city))
        destination_hub = place_cache.get((option.destination_hub, request.destination))
        if not origin_address:
            warnings.append("未提供详细出发地址，暂未计算出发地到机场/车站的接驳路线。")
        elif not origin_hub:
            warnings.append("无法唯一确认出发机场/车站，未生成第一程路线。")
        else:
            first_mile = route_cache.get(self._route_key(origin_address, origin_hub, origin_city))
            if first_mile is None:
                warnings.append("高德暂未能计算第一程接驳路线。")
        hotel_address = place_cache.get((hotel.address or hotel.name, request.destination)) if hotel else None
        if hotel and destination_hub and hotel_address:
            last_mile = route_cache.get(self._route_key(destination_hub, hotel_address, request.destination))
            if last_mile is None:
                warnings.append("高德暂未能计算到达枢纽到酒店的路线。")
        elif hotel:
            warnings.append("无法唯一确认到达枢纽或酒店位置，未生成最后一程路线。")
        elif self._nights(request) > 0:
            warnings.append("飞猪本次未返回可用酒店，最后一程需待选定住宿后计算。")

        if return_option:
            return_origin_hub = place_cache.get((return_option.origin_hub, request.destination))
            return_destination_hub = place_cache.get((return_option.destination_hub, origin_city))
            if hotel_address and return_origin_hub:
                return_first_mile = route_cache.get(
                    self._route_key(hotel_address, return_origin_hub, request.destination)
                )
                if return_first_mile is None:
                    warnings.append("高德暂未能计算酒店到返程机场/车站的路线。")
            elif self._nights(request) > 0:
                warnings.append("无法唯一确认酒店或返程枢纽，未生成返程第一段接驳。")
            if origin_address and return_destination_hub:
                return_last_mile = route_cache.get(
                    self._route_key(return_destination_hub, origin_address, origin_city)
                )
                if return_last_mile is None:
                    warnings.append("高德暂未能计算返程枢纽到出发地址的路线。")
            elif not origin_address:
                warnings.append("未提供详细出发地址，暂未计算返程到家接驳路线。")

        destination_routes: list[RouteLeg] = []
        attraction_address = place_cache.get(
            (attractions[0].address or attractions[0].name, request.destination)
        ) if attractions else None
        if hotel and hotel_address and attraction_address:
            destination_route = route_cache.get(
                self._route_key(hotel_address, attraction_address, request.destination)
            )
            if destination_route is not None:
                destination_routes.append(destination_route)
            else:
                warnings.append("目的地酒店到景点的市内路线暂不可用。")

        buffer_minutes = 120 if option.mode == "flight" else 45
        durations = [option.duration_minutes, first_mile.duration_minutes if first_mile else None, last_mile.duration_minutes if last_mile else None]
        outbound_duration = sum(value for value in durations if value is not None) + buffer_minutes if option.duration_minutes is not None else None
        return_buffer = 120 if return_option and return_option.mode == "flight" else (45 if return_option else 0)
        return_durations = [
            return_option.duration_minutes if return_option else None,
            return_first_mile.duration_minutes if return_first_mile else None,
            return_last_mile.duration_minutes if return_last_mile else None,
        ]
        return_duration = (
            sum(value for value in return_durations if value is not None) + return_buffer
            if return_option and return_option.duration_minutes is not None else None
        )
        nights = self._nights(request)
        required_prices = [option.price]
        if return_option:
            required_prices.append(return_option.price)
        if nights:
            required_prices.append(hotel.price if hotel else None)
        known_total = None
        if all(price is not None for price in required_prices) and request.children == 0:
            ticket_total = float(option.price or 0)
            if return_option:
                ticket_total += float(return_option.price or 0)
            known_total = ticket_total * request.adults + (float(hotel.price or 0) * nights if hotel else 0)
        if request.children:
            warnings.append("儿童票价和入住费用需在飞猪详情页按年龄确认，未计入已知总价。")
        if any(price is None for price in required_prices):
            warnings.append("部分商品未返回价格，请在飞猪详情页确认实时报价。")
        if option.jump_url is None:
            warnings.append("飞猪未返回该去程班次的可用详情链接。")
        if return_option and return_option.jump_url is None:
            warnings.append("飞猪未返回该返程班次的可用详情链接。")

        titles = {"budget": "省钱方案", "balanced": "均衡方案", "fast": "省时方案"}
        if strategy == "budget" and known_total is None:
            reason = "当前候选价格不完整，按可用价格与耗时择优；请在详情页确认后再比较。"
        elif strategy == "budget":
            reason = "在价格完整的候选中优先选择已知总价较低的组合。"
        elif strategy == "fast":
            reason = "优先选择城际耗时更短、换乘更少的组合，并计入接驳与候乘缓冲。"
        else:
            reason = "综合已知价格、耗时、换乘次数和住宿评分选出的稳妥组合。"
        return TravelRecommendationCard(
            strategy=strategy, title=titles[strategy], reason=reason, intercity=option,
            return_intercity=return_option,
            first_mile=first_mile, last_mile=last_mile,
            return_first_mile=return_first_mile, return_last_mile=return_last_mile,
            destination_routes=destination_routes,
            hotel=hotel, hotel_alternatives=[item for item in hotels if not hotel or item.id != hotel.id][:2],
            attractions=attractions[:3], products=products[:3], known_total_price=known_total,
            total_duration_minutes=outbound_duration,
            outbound_total_duration_minutes=outbound_duration,
            return_total_duration_minutes=return_duration,
            buffer_minutes=buffer_minutes, return_buffer_minutes=return_buffer,
            hotel_nights=nights, warnings=warnings,
        )

    def recommend(self, request: TravelRecommendationRequest, progress: Callable[..., None] | None = None) -> TravelRecommendationResponse:
        report = progress or (lambda _stage, _message, _state="running": None)
        report("fliggy_search", "正在搜索航班、火车、酒店与旅行商品", "running")
        jobs: dict[str, Any] = {}
        failures: list[str] = []
        service_errors: list[FliggyServiceError] = []
        results: dict[str, Any] = {"outbound": [], "return": [], "hotels": [], "attractions": [], "products": []}
        directions = ["outbound", "return"] if request.return_date else ["outbound"]
        with ThreadPoolExecutor(max_workers=7) as executor:
            for direction in directions:
                for mode in request.preferences.intercity_modes:
                    key = f"{direction}_{mode}"
                    jobs[key] = executor.submit(self.fliggy.search_intercity, request, mode, direction)
            if self._nights(request) > 0:
                jobs["hotels"] = executor.submit(self.fliggy.search_hotels, request)
            jobs["attractions"] = executor.submit(self.fliggy.search_attractions, request)
            jobs["products"] = executor.submit(self.fliggy.search_products, request)
            reverse = {future: name for name, future in jobs.items()}
            for future in as_completed(reverse):
                name = reverse[future]
                try:
                    value = future.result()[:10]
                    if name.startswith("outbound_"):
                        results["outbound"].extend(value)
                    elif name.startswith("return_"):
                        results["return"].extend(value)
                    else:
                        results[name] = value
                except FliggyServiceError as exc:
                    failures.append(f"{name}: {exc}")
                    service_errors.append(exc)
                except Exception:
                    failures.append(f"{name}: 服务暂不可用")

        outbound = list(results["outbound"])
        returning = list(results["return"])
        if not outbound or (request.return_date and not returning):
            for code in (
                "FLIGGY_NOT_CONFIGURED", "FLIGGY_CLI_MISSING", "FLIGGY_AUTH_FAILED",
                "FLIGGY_NETWORK_ERROR", "FLIGGY_RATE_LIMITED", "FLIGGY_TIMEOUT",
            ):
                match = next((error for error in service_errors if error.code == code), None)
                if match:
                    raise TravelRecommendationError(str(match), match.code)
            missing_leg = "返程" if outbound and request.return_date else "去程"
            raise TravelRecommendationError(
                f"飞猪未返回可用{missing_leg}航班或火车，请检查日期、时间范围、城市名称，或放宽时段后重试。",
                "NO_INTERCITY_RESULTS",
            )
        hotels = list(results["hotels"])[:5]
        attractions = list(results["attractions"])[:5]
        products = list(results["products"])[:5]
        report("fliggy_search", "飞猪交通与商品搜索完成", "degraded" if failures else "completed")

        used_outbound: set[str] = set()
        used_return: set[str] = set()
        choices: list[_CardChoice] = []
        for strategy in ("budget", "balanced", "fast"):
            option = self._pick_intercity(outbound, strategy, used_outbound)
            used_outbound.add(option.id)
            return_option = self._pick_intercity(returning, strategy, used_return) if returning else None
            if return_option:
                used_return.add(return_option.id)
            choices.append(_CardChoice(strategy, option, return_option, self._pick_hotel(hotels, strategy)))

        origin_city = request.origin.city or request.origin.text
        place_specs: set[tuple[str, str]] = set()
        for choice in choices:
            place_specs.add((choice.option.origin_hub, origin_city))
            place_specs.add((choice.option.destination_hub, request.destination))
            if choice.hotel:
                place_specs.add((choice.hotel.address or choice.hotel.name, request.destination))
            if choice.return_option:
                place_specs.add((choice.return_option.origin_hub, request.destination))
                place_specs.add((choice.return_option.destination_hub, origin_city))
        if attractions:
            place_specs.add((attractions[0].address or attractions[0].name, request.destination))

        deadline = time.monotonic() + self.route_stage_timeout
        report("amap_routes", "正在匹配枢纽、酒店并计算高德接驳路线", "running")
        place_jobs = {
            spec: (lambda name=spec[0], city=spec[1]: self._resolve_place(name, city, {}))
            for spec in place_specs
        }
        place_cache, place_failed, place_timed_out = self._run_bounded(place_jobs, deadline)
        place_failed.update(spec for spec in place_specs if not place_cache.get(spec))

        route_specs: set[tuple[str, str, str, str]] = set()
        origin_address = self._detailed_origin(request)
        for choice in choices:
            origin_hub = place_cache.get((choice.option.origin_hub, origin_city))
            destination_hub = place_cache.get((choice.option.destination_hub, request.destination))
            hotel_address = place_cache.get(
                (choice.hotel.address or choice.hotel.name, request.destination)
            ) if choice.hotel else None
            if origin_address and origin_hub:
                route_specs.add(self._route_key(origin_address, origin_hub, origin_city))
            if destination_hub and hotel_address:
                route_specs.add(self._route_key(destination_hub, hotel_address, request.destination))
            if choice.return_option:
                return_origin_hub = place_cache.get((choice.return_option.origin_hub, request.destination))
                return_destination_hub = place_cache.get((choice.return_option.destination_hub, origin_city))
                if hotel_address and return_origin_hub:
                    route_specs.add(self._route_key(hotel_address, return_origin_hub, request.destination))
                if origin_address and return_destination_hub:
                    route_specs.add(self._route_key(return_destination_hub, origin_address, origin_city))
            if hotel_address and attractions:
                attraction_address = place_cache.get(
                    (attractions[0].address or attractions[0].name, request.destination)
                )
                if attraction_address:
                    route_specs.add(self._route_key(hotel_address, attraction_address, request.destination))

        coordinate_specs = {
            (address, spec[2])
            for spec in route_specs
            for address in spec[:2]
        }
        coordinate_jobs = {
            spec: (lambda address=spec[0], city=spec[1]: self._amap_call("geocode", address, city))
            for spec in coordinate_specs
        }
        if coordinate_jobs:
            report("amap_routes", f"正在确认 {len(coordinate_jobs)} 个接驳地点坐标", "running")
        coordinate_cache, coordinate_failed, coordinate_timed_out = self._run_bounded(coordinate_jobs, deadline)
        for spec in coordinate_failed:
            coordinate_cache[spec] = None
        coordinate_lock = threading.Lock()
        route_jobs = {
            spec: (
                lambda value=spec: self._route(
                    value[0], value[1], value[2], value[3], coordinate_cache, coordinate_lock
                )
            )
            for spec in route_specs
        }
        route_cache, route_failed, route_timed_out = self._run_bounded(
            route_jobs,
            deadline,
            lambda completed, total: report(
                "amap_routes", f"正在计算接驳路线，已完成 {completed}/{total} 条", "running"
            ),
        )
        degraded = bool(
            place_failed or coordinate_failed or route_failed
            or place_timed_out or coordinate_timed_out or route_timed_out
        )
        if degraded:
            failures.append("amap_routes: 部分高德地点或接驳路线超时，已返回其余可用结果")
        cards = [
            self._build_card(choice, request, hotels, attractions, products, place_cache, route_cache)
            for choice in choices
        ]
        completed_routes = len(route_cache)
        report(
            "amap_routes",
            f"接驳路线计算完成（{completed_routes}/{len(route_specs)} 条可用）",
            "degraded" if degraded else "completed",
        )
        report("ranking", "正在比较省钱、均衡和省时方案", "running")
        response = TravelRecommendationResponse(
            criteria=request, cards=cards, fetched_at=datetime.now(timezone.utc).isoformat(),
            partial_failures=failures,
            message="已组合飞猪实时商品与高德接驳路线。" if not failures else "已返回可用结果，部分数据源暂时不可用。",
        )
        report("ranking", "出行方案比较完成", "completed")
        return response


_travel_service: TravelRecommendationService | None = None


def get_travel_recommendation_service() -> TravelRecommendationService:
    global _travel_service
    if _travel_service is None:
        _travel_service = TravelRecommendationService()
    return _travel_service
