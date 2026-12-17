"""高德地图MCP服务封装"""

from typing import List, Dict, Any, Optional
import json
import os
import queue
import re
import threading
import time
import httpx
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from ..agent_runtime.tools import MCPTool
from ..config import get_settings
from ..models.schemas import Location, POIInfo, RouteInfo, WeatherInfo

# 全局MCP工具实例
_amap_mcp_tool = None
AMAP_MCP_REQUIREMENTS = str(Path(__file__).resolve().parents[2] / "amap-mcp-requirements.txt")
_amap_http_client: httpx.Client | None = None
_amap_http_lock = threading.Lock()


class _AmapRequestLimiter:
    """Process-wide spacing for direct Amap Web Service requests."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._next_allowed_at = 0.0

    def acquire(self, qps: float) -> None:
        # A non-positive setting is treated as no configured cap.  The default
        # is deliberately conservative because a planner makes several calls
        # concurrently and many basic Amap keys allow only a small QPS.
        if qps <= 0:
            return
        interval = 1 / qps
        with self._lock:
            now = time.monotonic()
            wait_seconds = max(0.0, self._next_allowed_at - now)
            self._next_allowed_at = max(now, self._next_allowed_at) + interval
        if wait_seconds:
            time.sleep(wait_seconds)


_amap_request_limiter = _AmapRequestLimiter()


def _amap_web_get(path: str, params: dict[str, Any]) -> dict[str, Any]:
    """Call the official Web Service without the host's failing HTTPS proxy."""
    global _amap_http_client
    settings = get_settings()
    with _amap_http_lock:
        if _amap_http_client is None:
            _amap_http_client = httpx.Client(
                base_url="https://restapi.amap.com",
                timeout=settings.amap_mcp_timeout_seconds,
                trust_env=False,
            )
        client = _amap_http_client
    retries = max(0, settings.amap_web_retry_count)
    for attempt in range(retries + 1):
        _amap_request_limiter.acquire(settings.amap_web_qps)
        try:
            response = client.get(path, params={"key": settings.amap_service_key, **params})
            response.raise_for_status()
            payload = response.json()
        except Exception as exc:
            # httpx exceptions may contain the full query string (and therefore the
            # key), so never include the original exception in this public error.
            raise RuntimeError("高德 Web 服务连接失败，请稍后重试。") from exc
        if not isinstance(payload, dict):
            raise RuntimeError("高德 Web 服务返回格式无效。")
        if str(payload.get("status", "1")) == "1":
            return payload
        info = str(payload.get("info") or "请求失败")
        if info != "CUQPS_HAS_EXCEEDED_THE_LIMIT" or attempt == retries:
            raise RuntimeError(f"高德 Web 服务返回错误：{info}")
        # The following acquisition is already globally rate limited. Add a
        # small increasing delay so a provider-side one-second window can roll.
        time.sleep((attempt + 1) / max(settings.amap_web_qps, 1.0))
    raise AssertionError("unreachable")


def amap_mcp_env() -> dict[str, str]:
    """Build the child environment without sending Amap through a broken HTTPS proxy.

    The host remains an HTTPS connection to Amap; only proxy inheritance is
    disabled for that host.  This avoids TLS EOF failures observed from the
    machine-wide proxy while preserving proxy settings for every other host.
    """
    settings = get_settings()
    bypass_host = "restapi.amap.com"

    def append_host(value: str) -> str:
        entries = [item.strip() for item in value.split(",") if item.strip()]
        if bypass_host not in entries:
            entries.append(bypass_host)
        return ",".join(entries)

    return {
        "AMAP_MAPS_API_KEY": settings.amap_service_key,
        "NO_PROXY": append_host(os.environ.get("NO_PROXY", "")),
        "no_proxy": append_host(os.environ.get("no_proxy", "")),
    }


def _create_amap_mcp_tool() -> MCPTool:
    settings = get_settings()
    if not settings.amap_service_key:
        raise ValueError("高德 Web 服务 Key未配置，请在 .env 中设置 AMAP_WEB_SERVICE_KEY")
    return MCPTool(
        name="amap",
        description="高德地图服务,支持POI搜索、路线规划、天气查询等功能",
        server_command=["uvx", "--python", "3.11", "--with-requirements", AMAP_MCP_REQUIREMENTS, "amap-mcp-server"],
        env=amap_mcp_env(),
        auto_expand=True,
        request_timeout=settings.amap_mcp_timeout_seconds,
        startup_timeout=settings.amap_mcp_startup_timeout_seconds,
    )


def get_amap_mcp_tool() -> MCPTool:
    """
    获取高德地图MCP工具实例(单例模式)
    
    Returns:
        MCPTool实例
    """
    global _amap_mcp_tool
    
    if _amap_mcp_tool is None:
        _amap_mcp_tool = _create_amap_mcp_tool()
        
    return _amap_mcp_tool


class AmapService:
    """高德地图服务封装类"""
    
    def __init__(self, mcp_tool: MCPTool | None = None):
        """初始化服务"""
        self.mcp_tool = mcp_tool or get_amap_mcp_tool()

    @staticmethod
    def _payload(result: str) -> Dict[str, Any]:
        """Extract the first JSON object from MCP text without hiding bad data."""
        try:
            payload = json.loads(result)
        except json.JSONDecodeError:
            match = re.search(r'\{.*\}', result, re.DOTALL)
            if not match:
                raise ValueError("高德 MCP 返回中没有可解析的 JSON 数据")
            try:
                payload = json.loads(match.group())
            except json.JSONDecodeError as exc:
                raise ValueError("高德 MCP 返回的 JSON 格式无效") from exc
        if not isinstance(payload, dict):
            raise ValueError("高德 MCP 返回必须是 JSON 对象")
        if payload.get("error"):
            raise ValueError("高德服务请求失败，请稍后重试")
        return payload

    @staticmethod
    def _items(payload: Dict[str, Any], *keys: str) -> list[Dict[str, Any]]:
        for key in keys:
            value = payload.get(key)
            if isinstance(value, list):
                return value
            if isinstance(value, dict):
                return value.get("pois") or value.get("lives") or value.get("forecasts") or []
        returned = payload.get("return")
        if isinstance(returned, list):
            return returned
        if isinstance(returned, dict):
            return returned.get("pois") or returned.get("lives") or returned.get("forecasts") or returned.get("geocodes") or []
        data = payload.get("data")
        if isinstance(data, dict):
            return data.get("pois") or data.get("lives") or data.get("forecasts") or []
        return []

    @staticmethod
    def _location(item: Dict[str, Any]) -> Location:
        value = item.get("location") or item.get("lnglat") or ""
        if isinstance(value, str) and "," in value:
            longitude, latitude = value.split(",", 1)
        elif isinstance(value, dict):
            longitude, latitude = value.get("lng") or value.get("longitude"), value.get("lat") or value.get("latitude")
        else:
            longitude, latitude = item.get("longitude"), item.get("latitude")
        try:
            return Location(longitude=float(longitude), latitude=float(latitude))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"POI {item.get('name', '')} 缺少有效坐标") from exc

    @staticmethod
    def _optional_text(value: Any) -> str | None:
        """Normalize inconsistent optional fields returned by Amap.

        Amap normally returns ``tel`` as a string, but some POIs return an
        empty list (and occasionally a list of phone numbers).  Do not let an
        optional display field invalidate an otherwise usable POI.
        """
        if value is None:
            return None
        if isinstance(value, str):
            return value.strip() or None
        if isinstance(value, (list, tuple, set)):
            parts = [str(part).strip() for part in value if isinstance(part, (str, int, float)) and str(part).strip()]
            return "; ".join(parts) or None
        if isinstance(value, (int, float)):
            return str(value)
        return None

    @staticmethod
    def _route_info(payload: Dict[str, Any], route_type: str) -> RouteInfo:
        returned = payload.get("return")
        if isinstance(returned, list) and returned:
            returned = returned[0]
        route = payload.get("route") or payload.get("data") or returned or payload
        if not isinstance(route, dict):
            raise ValueError("高德路线响应缺少 route 对象")
        paths = route.get("paths") or route.get("transits") or []
        if not isinstance(paths, list) or not paths:
            raise ValueError("高德未返回可用路线")
        first = paths[0]
        segments = first.get("segments") or first.get("steps") or []
        steps: list[str] = []
        walking_distance = 0.0
        transfers = 0
        if isinstance(segments, list):
            for segment in segments[:12]:
                if not isinstance(segment, dict):
                    continue
                instruction = segment.get("instruction") or segment.get("name")
                if instruction:
                    steps.append(str(instruction))
                walking = segment.get("walking")
                if isinstance(walking, dict):
                    walking_distance += float(walking.get("distance") or 0)
                bus = segment.get("bus")
                if isinstance(bus, dict) and bus.get("buslines"):
                    transfers += 1
        transfers = max(0, transfers - 1)
        description = first.get("strategy") or ("；".join(steps[:3]) if steps else "路线规划成功")
        return RouteInfo(
            distance=float(first.get("distance") or route.get("distance") or 0),
            duration=int(float(first.get("duration") or route.get("duration") or 0)),
            route_type=route_type, description=str(description), transfers=transfers,
            walking_distance=walking_distance, steps=steps,
        )
    
    def search_poi(self, keywords: str, city: str, citylimit: bool = True) -> List[POIInfo]:
        """
        搜索POI
        
        Args:
            keywords: 搜索关键词
            city: 城市
            citylimit: 是否限制在城市范围内
            
        Returns:
            POI信息列表
        """
        try:
            payload = _amap_web_get("/v3/place/text", {
                "keywords": keywords, "city": city,
                "citylimit": str(citylimit).lower(), "offset": "10", "page": "1",
            })
            items = self._items(payload, "pois", "return", "data")
            pois: list[POIInfo] = []
            for item in items[:10]:
                if not item.get("name"):
                    continue
                try:
                    location = self._location(item)
                except ValueError:
                    # The current MCP text-search response may omit coordinates.
                    # Resolve the returned official address/name instead of inventing one.
                    try:
                        location = self.geocode(str(item.get("address") or item["name"]), city)
                    except RuntimeError:
                        continue
                pois.append(POIInfo(
                    id=str(item.get("id") or item.get("poi_id") or ""), name=item["name"],
                    type=item.get("type") or item.get("typecode") or "", address=item.get("address") or "",
                    location=location, tel=self._optional_text(item.get("tel")),
                ))
            return pois
        except Exception as e:
            raise RuntimeError(f"高德 POI 搜索失败: {e}") from e

    def resolve_place(self, name: str, city: str) -> str | None:
        """Resolve one hub/hotel name without geocoding every POI candidate."""
        try:
            payload = _amap_web_get("/v3/place/text", {
                "keywords": name, "city": city, "citylimit": "true",
                "offset": "10", "page": "1",
            })
            items = self._items(payload, "pois", "return", "data")
            normalized = name.replace(" ", "").rstrip("站机场")
            matches = [
                item for item in items
                if normalized and normalized in str(item.get("name") or "").replace(" ", "").rstrip("站机场")
            ]
            if len(matches) == 1:
                return str(matches[0].get("address") or matches[0].get("name") or name)
            exact = [item for item in matches if str(item.get("name") or "").replace(" ", "") == name.replace(" ", "")]
            if len(exact) == 1:
                return str(exact[0].get("address") or exact[0].get("name") or name)
            if matches:
                return None
            self.geocode(name, city)
            return name
        except Exception as exc:
            raise RuntimeError(f"高德地点匹配失败: {exc}") from exc
    
    def get_weather(self, city: str) -> List[WeatherInfo]:
        """
        查询天气
        
        Args:
            city: 城市名称
            
        Returns:
            天气信息列表
        """
        try:
            payload = _amap_web_get("/v3/weather/weatherInfo", {
                "city": city, "extensions": "all",
            })
            items = self._items(payload, "forecasts", "lives", "data")
            if items and isinstance(items[0].get("casts"), list):
                items = items[0]["casts"]
            return [WeatherInfo(date=item.get("date") or item.get("reporttime", "")[:10],
                                day_weather=item.get("dayweather") or item.get("weather", ""),
                                night_weather=item.get("nightweather") or item.get("weather", ""),
                                day_temp=item.get("daytemp") or item.get("temperature", 0),
                                night_temp=item.get("nighttemp") or item.get("temperature", 0),
                                wind_direction=item.get("daywind") or item.get("winddirection", ""),
                                wind_power=item.get("daypower") or item.get("windpower", "")) for item in items]
        except Exception as e:
            raise RuntimeError(f"高德天气查询失败: {e}") from e
    
    def plan_route(
        self,
        origin_address: str,
        destination_address: str,
        origin_city: Optional[str] = None,
        destination_city: Optional[str] = None,
        route_type: str = "walking"
    ) -> Dict[str, Any]:
        """
        规划路线
        
        Args:
            origin_address: 起点地址
            destination_address: 终点地址
            origin_city: 起点城市
            destination_city: 终点城市
            route_type: 路线类型 (walking/driving/transit)
            
        Returns:
            路线信息
        """
        try:
            origin = self.geocode(origin_address, origin_city)
            destination = self.geocode(destination_address, destination_city)
            return self.plan_route_by_locations(
                origin, destination, origin_city or destination_city,
                route_type, destination_city,
            )
        except Exception as e:
            raise RuntimeError(f"高德路线规划失败: {e}") from e

    def plan_route_by_locations(
        self,
        origin: Location,
        destination: Location,
        city: Optional[str] = None,
        route_type: str = "walking",
        destination_city: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Plan from verified coordinates and avoid two redundant geocoding calls."""
        try:
            endpoint_map = {
                "walking": "/v3/direction/walking",
                "driving": "/v3/direction/driving",
                "transit": "/v3/direction/transit/integrated",
            }
            arguments: dict[str, str] = {
                "origin": f"{origin.longitude},{origin.latitude}",
                "destination": f"{destination.longitude},{destination.latitude}",
            }
            if route_type == "transit" and city:
                arguments.update({"city": city, "cityd": destination_city or city})
            payload = _amap_web_get(
                endpoint_map.get(route_type, endpoint_map["walking"]), arguments
            )
            return self._route_info(payload, route_type).model_dump()
        except Exception as exc:
            raise RuntimeError(f"高德坐标路线规划失败: {exc}") from exc
    
    def geocode(self, address: str, city: Optional[str] = None) -> Location:
        """
        地理编码(地址转坐标)

        Args:
            address: 地址
            city: 城市

        Returns:
            经纬度坐标
        """
        try:
            arguments = {"address": address}
            if city:
                arguments["city"] = city

            payload = _amap_web_get("/v3/geocode/geo", arguments)
            items = self._items(payload, "geocodes", "return", "data")
            if not items:
                data = payload.get("data")
                if isinstance(data, dict) and data.get("location"):
                    items = [data]
            if not items:
                raise ValueError("高德未找到该地址")
            return self._location(items[0])
        except Exception as e:
            raise RuntimeError(f"高德地理编码失败: {e}") from e

    def reverse_geocode(self, location: Location) -> Dict[str, str]:
        """将用户授权的坐标转换为可确认的地址，不记录原始响应。"""
        try:
            payload = _amap_web_get("/v3/geocode/regeo", {
                "location": f"{location.longitude},{location.latitude}",
                "extensions": "base",
            })
            returned = payload.get("return")
            if isinstance(returned, list) and returned:
                returned = returned[0]
            regeocode = payload.get("regeocode") or payload.get("data") or returned or payload
            if not isinstance(regeocode, dict):
                raise ValueError("高德逆地理编码响应格式无效")
            component = regeocode.get("addressComponent") or regeocode.get("address_component") or {}
            address = regeocode.get("formatted_address") or regeocode.get("formattedAddress")
            city = component.get("city") or component.get("province") or ""
            if isinstance(city, list):
                city = city[0] if city else ""
            if not address:
                raise ValueError("高德未返回可读地址")
            return {"address": str(address), "city": str(city)}
        except Exception as exc:
            raise RuntimeError(f"高德逆地理编码失败: {exc}") from exc

    def get_poi_detail(self, poi_id: str) -> Dict[str, Any]:
        """
        获取POI详情

        Args:
            poi_id: POI ID

        Returns:
            POI详情信息
        """
        try:
            result = self.mcp_tool.run({
                "action": "call_tool",
                "tool_name": "maps_search_detail",
                "arguments": {
                    "id": poi_id
                }
            })

            print(f"POI详情结果: {result[:200]}...")

            # 解析结果并提取图片
            import json
            import re

            # 尝试从结果中提取JSON
            json_match = re.search(r'\{.*\}', result, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group())
                return data

            return {"raw": result}

        except Exception as e:
            print(f"❌ 获取POI详情失败: {str(e)}")
            return {}


class AmapServicePool:
    """Small pool of independent MCP sessions for concurrent Amap requests."""

    def __init__(self, services: list[AmapService]) -> None:
        if not services:
            raise ValueError("高德服务池不能为空")
        self.services = services
        self._available: queue.Queue[AmapService] = queue.Queue()
        for service in services:
            self._available.put(service)

    def call(self, method: str, *args: Any, **kwargs: Any) -> Any:
        service = self._available.get()
        try:
            return getattr(service, method)(*args, **kwargs)
        finally:
            self._available.put(service)

    def prewarm(self) -> None:
        # Core calls use the official Web API client.  Avoid cold-starting one
        # uvx subprocess per pool slot merely for the legacy detail helper.
        _amap_web_get("/v3/weather/weatherInfo", {"city": "北京", "extensions": "base"})

    def close(self) -> None:
        seen: set[int] = set()
        for service in self.services:
            tool = service.mcp_tool
            if id(tool) not in seen:
                tool.close()
                seen.add(id(tool))


# 创建全局服务实例
_amap_service = None
_amap_route_pool: AmapServicePool | None = None


def get_amap_service() -> AmapService:
    """获取高德地图服务实例(单例模式)"""
    global _amap_service
    
    if _amap_service is None:
        _amap_service = AmapService()
    
    return _amap_service


def get_amap_route_pool() -> AmapServicePool:
    global _amap_route_pool
    if _amap_route_pool is None:
        size = max(1, min(get_settings().amap_route_max_concurrency, 4))
        services = [get_amap_service()]
        services.extend(AmapService(_create_amap_mcp_tool()) for _ in range(size - 1))
        _amap_route_pool = AmapServicePool(services)
    return _amap_route_pool


def close_amap_service() -> None:
    """Close the long-lived stdio MCP process during application shutdown."""
    global _amap_mcp_tool, _amap_service, _amap_route_pool, _amap_http_client
    if _amap_route_pool is not None:
        _amap_route_pool.close()
    elif _amap_mcp_tool is not None:
        _amap_mcp_tool.close()
    _amap_route_pool = None
    _amap_mcp_tool = None
    _amap_service = None
    if _amap_http_client is not None:
        _amap_http_client.close()
        _amap_http_client = None

