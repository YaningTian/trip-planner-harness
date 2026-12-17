"""数据模型定义"""

import re
from typing import Any, Dict, List, Literal, Optional, Union
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from datetime import datetime
from zoneinfo import ZoneInfo


# ============ 请求模型 ============

class TripRequest(BaseModel):
    """旅行规划请求"""
    model_config = ConfigDict(json_schema_extra={"example": {
        "city": "北京", "start_date": "2026-06-01", "end_date": "2026-06-03",
        "travel_days": 3, "transportation": "公共交通", "accommodation": "经济型酒店",
        "preferences": ["历史文化", "美食"], "free_text_input": "希望多安排一些博物馆",
    }})
    city: str = Field(..., description="目的地城市", json_schema_extra={"example": "北京"})
    start_date: str = Field(..., description="开始日期 YYYY-MM-DD", json_schema_extra={"example": "2026-06-01"})
    end_date: str = Field(..., description="结束日期 YYYY-MM-DD", json_schema_extra={"example": "2026-06-03"})
    travel_days: int = Field(..., description="旅行天数", ge=1, le=30, json_schema_extra={"example": 3})
    transportation: str = Field(..., description="交通方式", json_schema_extra={"example": "公共交通"})
    accommodation: str = Field(..., description="住宿偏好", json_schema_extra={"example": "经济型酒店"})
    preferences: List[str] = Field(default_factory=list, description="旅行偏好标签", json_schema_extra={"example": ["历史文化", "美食"]})
    free_text_input: Optional[str] = Field(default="", description="额外要求", json_schema_extra={"example": "希望多安排一些博物馆"})
    origin: Optional[str] = Field(default=None, max_length=200, description="出发地（可选）")
    adults: int = Field(default=1, ge=1, le=20, description="成人数")
    children: int = Field(default=0, ge=0, le=20, description="儿童数")
    budget_limit: Optional[float] = Field(default=None, ge=0, description="用户总预算上限（CNY）")
    must_visit: List[str] = Field(default_factory=list, description="必须安排的地点")
    avoid_pois: List[str] = Field(default_factory=list, description="明确排除的地点")
    dietary_requirements: List[str] = Field(default_factory=list, description="饮食要求")
    accessibility_needs: List[str] = Field(default_factory=list, description="无障碍或行动能力要求")
    arrival_time: Optional[str] = Field(default=None, description="抵达目的地的时间 HH:MM")
    departure_time: Optional[str] = Field(default=None, description="离开目的地的时间 HH:MM")

    @model_validator(mode="after")
    def validate_dates_and_days(self):
        try:
            start = datetime.strptime(self.start_date, "%Y-%m-%d").date()
            end = datetime.strptime(self.end_date, "%Y-%m-%d").date()
        except ValueError as exc:
            raise ValueError("日期必须使用 YYYY-MM-DD 格式") from exc
        actual_days = (end - start).days + 1
        if actual_days < 1:
            raise ValueError("结束日期不能早于开始日期")
        if actual_days != self.travel_days:
            raise ValueError("travel_days 必须与开始、结束日期相符")
        overlap = {"".join(item.lower().split()) for item in self.must_visit} & {
            "".join(item.lower().split()) for item in self.avoid_pois
        }
        if overlap:
            raise ValueError("必去地点与排除地点不能重复")
        return self

    @field_validator("arrival_time", "departure_time")
    @classmethod
    def validate_clock_time(cls, value: Optional[str]) -> Optional[str]:
        if value in (None, ""):
            return None
        text = str(value).strip()
        match = re.fullmatch(r"(\d{1,2}):(\d{2})", text)
        if not match or int(match.group(1)) > 23 or int(match.group(2)) > 59:
            raise ValueError("时间必须使用 HH:MM 格式")
        return f"{int(match.group(1)):02d}:{int(match.group(2)):02d}"
    
class POISearchRequest(BaseModel):
    """POI搜索请求"""
    keywords: str = Field(..., description="搜索关键词", json_schema_extra={"example": "故宫"})
    city: str = Field(..., description="城市", json_schema_extra={"example": "北京"})
    citylimit: bool = Field(default=True, description="是否限制在城市范围内")


class RouteRequest(BaseModel):
    """路线规划请求"""
    origin_address: str = Field(..., description="起点地址", json_schema_extra={"example": "北京市朝阳区阜通东大街6号"})
    destination_address: str = Field(..., description="终点地址", json_schema_extra={"example": "北京市海淀区上地十街10号"})
    origin_city: Optional[str] = Field(default=None, description="起点城市")
    destination_city: Optional[str] = Field(default=None, description="终点城市")
    route_type: str = Field(default="walking", description="路线类型: walking/driving/transit")


class UserLocation(BaseModel):
    """用户明确提供或授权获取的位置。"""
    text: str = Field(default="", max_length=200)
    city: str = Field(default="", max_length=60)
    longitude: Optional[float] = Field(default=None, ge=-180, le=180)
    latitude: Optional[float] = Field(default=None, ge=-90, le=90)

    @model_validator(mode="after")
    def require_text_or_coordinates(self):
        if not self.text and (self.longitude is None or self.latitude is None):
            raise ValueError("位置必须包含地址或完整经纬度")
        return self


class TravelPreferences(BaseModel):
    intercity_modes: List[Literal["flight", "train"]] = Field(default_factory=lambda: ["flight", "train"], min_length=1)
    budget: Optional[float] = Field(default=None, ge=0)
    departure_time: Optional[str] = Field(default=None, max_length=40)
    return_time: Optional[str] = Field(default=None, max_length=40)
    direct_only: bool = False
    cabin_or_seat: Optional[str] = Field(default=None, max_length=40)
    hotel_stars: List[int] = Field(default_factory=list)
    accommodation: Optional[str] = Field(default=None, max_length=60)
    interests: List[str] = Field(default_factory=list)

    @field_validator("departure_time", "return_time", mode="before")
    @classmethod
    def validate_time_window(cls, value: Any) -> Any:
        if value in (None, ""):
            return None
        text = str(value).strip().replace(" ", "")
        aliases = {
            "上午": "06:00-12:00", "早上": "06:00-12:00", "早晨": "06:00-12:00", "中午": "11:00-14:00",
            "下午": "12:00-18:00", "晚上": "18:00-24:00", "夜间": "18:00-24:00",
            "晚间": "18:00-24:00",
            "全天": "不限", "任意": "不限", "都可以": "不限",
        }
        text = aliases.get(text, text)
        if text == "不限":
            return text
        match = re.fullmatch(r"(\d{1,2})(?::(\d{2}))?-(\d{1,2})(?::(\d{2}))?", text)
        if not match:
            raise ValueError("时间偏好必须是 HH:MM-HH:MM、上午/下午/晚上或不限")
        start_hour = int(match.group(1))
        start_minute = int(match.group(2) or 0)
        end_hour = int(match.group(3))
        end_minute = int(match.group(4) or 0)
        if not (0 <= start_hour <= 23 and 0 <= start_minute <= 59 and 0 <= end_hour <= 24 and 0 <= end_minute <= 59):
            raise ValueError("时间范围无效")
        if end_hour == 24 and end_minute != 0:
            raise ValueError("24 点只能写作 24:00")
        if start_hour * 60 + start_minute >= end_hour * 60 + end_minute:
            raise ValueError("时间范围结束时间必须晚于开始时间")
        return f"{start_hour:02d}:{start_minute:02d}-{end_hour:02d}:{end_minute:02d}"

    @field_validator("hotel_stars")
    @classmethod
    def validate_stars(cls, value: List[int]) -> List[int]:
        if any(star < 1 or star > 5 for star in value):
            raise ValueError("酒店星级必须在 1 到 5 之间")
        return sorted(set(value))


class TravelRecommendationRequest(BaseModel):
    origin: UserLocation
    destination: str = Field(..., min_length=1, max_length=60)
    departure_date: str
    return_date: Optional[str] = None
    adults: int = Field(default=1, ge=1, le=9)
    children: int = Field(default=0, ge=0, le=9)
    preferences: TravelPreferences = Field(default_factory=TravelPreferences)

    @model_validator(mode="after")
    def validate_travel_dates(self):
        try:
            departure = datetime.strptime(self.departure_date, "%Y-%m-%d").date()
            returning = datetime.strptime(self.return_date, "%Y-%m-%d").date() if self.return_date else None
        except ValueError as exc:
            raise ValueError("日期必须使用 YYYY-MM-DD 格式") from exc
        if departure < datetime.now(ZoneInfo("Asia/Shanghai")).date():
            raise ValueError("出发日期必须是今天或未来日期")
        if returning and returning < departure:
            raise ValueError("返程日期不能早于出发日期")
        return self


# ============ 响应模型 ============

class Location(BaseModel):
    """地理位置"""
    longitude: float = Field(..., description="经度")
    latitude: float = Field(..., description="纬度")


class SourceInfo(BaseModel):
    """A normalized provenance record attached to generated travel facts."""

    source_type: str = Field(..., description="数据来源类型，例如 amap_poi/rag_document/estimate")
    label: str = Field(..., description="面向用户展示的来源名称")
    reference_id: Optional[str] = Field(default=None, description="POI 或知识文档 ID")
    source_url: Optional[str] = Field(default=None, description="可访问的来源链接")
    fetched_at: Optional[str] = Field(default=None, description="数据查询或资料更新时间")
    data_level: str = Field(default="reference", description="live/stable/estimate/reference")
    license: Optional[str] = Field(default=None, description="资料许可证")
    rights_status: Optional[str] = Field(default=None, description="资料权利状态")
    reference_notice: Optional[str] = Field(default=None, description="来源使用提示")


class AttractionGuide(BaseModel):
    """Source-aware guide displayed for every planned attraction."""

    summary: str = Field(default="", description="景点攻略摘要")
    highlights: List[str] = Field(default_factory=list, description="核心亮点")
    visit_order: List[str] = Field(default_factory=list, description="建议游览顺序")
    recommended_time: str = Field(default="", description="建议到访时段")
    opening_hours_note: str = Field(default="", description="开放时间核验提示")
    reservation_note: str = Field(default="", description="预约核验提示")
    transport_tip: str = Field(default="", description="交通建议")
    practical_tips: List[str] = Field(default_factory=list, description="实用注意事项")
    content_level: Literal["mixed", "ai_advice"] = "ai_advice"
    sources: List[SourceInfo] = Field(default_factory=list)
    generation_notice: str = Field(default="AI 通用建议，请结合现场和官方信息核实。")


class Attraction(BaseModel):
    """景点信息"""
    name: str = Field(..., description="景点名称")
    address: str = Field(..., description="地址")
    location: Location = Field(..., description="经纬度坐标")
    visit_duration: int = Field(..., description="建议游览时间(分钟)")
    description: str = Field(..., description="景点描述")
    category: Optional[str] = Field(default="景点", description="景点类别")
    rating: Optional[float] = Field(default=None, description="评分")
    photos: Optional[List[str]] = Field(default_factory=list, description="景点图片URL列表")
    poi_id: Optional[str] = Field(default="", description="POI ID")
    image_url: Optional[str] = Field(default=None, description="图片URL")
    ticket_price: int = Field(default=0, description="门票价格(元)")
    start_time: Optional[str] = Field(default=None, pattern=r"^\d{2}:\d{2}$", description="计划开始时间")
    end_time: Optional[str] = Field(default=None, pattern=r"^\d{2}:\d{2}$", description="计划结束时间")
    source: Optional[SourceInfo] = Field(default=None, description="景点事实来源")
    guide: Optional[AttractionGuide] = Field(default=None, description="可展开的逐景点攻略")


class ItineraryRouteLeg(BaseModel):
    """A route connector between two concrete nodes in one day's itinerary."""

    origin: str
    destination: str
    origin_location: Optional[Location] = None
    destination_location: Optional[Location] = None
    mode: Literal["walking", "driving", "transit"] = "transit"
    status: Literal["available", "unavailable"] = "available"
    distance_meters: Optional[float] = Field(default=None, ge=0)
    duration_minutes: Optional[int] = Field(default=None, ge=0)
    transfers: int = Field(default=0, ge=0)
    walking_distance_meters: float = Field(default=0, ge=0)
    description: str = ""
    steps: List[str] = Field(default_factory=list)
    source: Optional[SourceInfo] = None


class Meal(BaseModel):
    """餐饮信息"""
    type: str = Field(..., description="餐饮类型: breakfast/lunch/dinner/snack")
    name: str = Field(..., description="餐饮名称")
    address: Optional[str] = Field(default=None, description="地址")
    location: Optional[Location] = Field(default=None, description="经纬度坐标")
    description: Optional[str] = Field(default=None, description="描述")
    estimated_cost: int = Field(default=0, description="预估费用(元)")
    start_time: Optional[str] = Field(default=None, pattern=r"^\d{2}:\d{2}$", description="计划用餐时间")
    end_time: Optional[str] = Field(default=None, pattern=r"^\d{2}:\d{2}$", description="计划用餐结束时间")
    poi_id: Optional[str] = Field(default="", description="餐饮 POI ID")
    source: Optional[SourceInfo] = Field(default=None, description="餐饮事实来源")


class Hotel(BaseModel):
    """酒店信息"""
    name: str = Field(..., description="酒店名称")
    address: str = Field(default="", description="酒店地址")
    location: Optional[Location] = Field(default=None, description="酒店位置")
    price_range: str = Field(default="", description="价格范围")
    rating: str = Field(default="", description="评分")
    distance: str = Field(default="", description="距离景点距离")
    type: str = Field(default="", description="酒店类型")
    estimated_cost: int = Field(default=0, description="预估费用(元/晚)")
    poi_id: Optional[str] = Field(default="", description="酒店 POI ID")
    source: Optional[SourceInfo] = Field(default=None, description="住宿事实来源")


class DayPlan(BaseModel):
    """单日行程"""
    date: str = Field(..., description="日期 YYYY-MM-DD")
    day_index: int = Field(..., description="第几天(从0开始)")
    description: str = Field(..., description="当日行程描述")
    transportation: str = Field(..., description="交通方式")
    accommodation: str = Field(..., description="住宿")
    hotel: Optional[Hotel] = Field(default=None, description="推荐酒店")
    attractions: List[Attraction] = Field(default=[], description="景点列表")
    meals: List[Meal] = Field(default=[], description="餐饮列表")
    route_legs: List[ItineraryRouteLeg] = Field(default_factory=list, description="当日真实路线连接")
    route_warnings: List[str] = Field(default_factory=list, description="当日路线降级说明")


class WeatherInfo(BaseModel):
    """天气信息"""
    date: str = Field(..., description="日期 YYYY-MM-DD")
    day_weather: str = Field(default="", description="白天天气")
    night_weather: str = Field(default="", description="夜间天气")
    day_temp: Union[int, str] = Field(default=0, description="白天温度")
    night_temp: Union[int, str] = Field(default=0, description="夜间温度")
    wind_direction: str = Field(default="", description="风向")
    wind_power: str = Field(default="", description="风力")
    source: Optional[SourceInfo] = Field(default=None, description="天气事实来源")

    @field_validator('day_temp', 'night_temp', mode='before')
    @classmethod
    def parse_temperature(cls, v):
        """解析温度,移除°C等单位"""
        if isinstance(v, str):
            # 移除°C, ℃等单位符号
            v = v.replace('°C', '').replace('℃', '').replace('°', '').strip()
            try:
                return int(v)
            except ValueError:
                return 0
        return v


class Budget(BaseModel):
    """预算信息"""
    total_attractions: int = Field(default=0, description="景点门票总费用")
    total_hotels: int = Field(default=0, description="酒店总费用")
    total_meals: int = Field(default=0, description="餐饮总费用")
    total_transportation: int = Field(default=0, description="交通总费用")
    total: int = Field(default=0, description="已知费用小计，不包括待确认价格")
    is_complete: bool = Field(default=False, description="是否已覆盖所有主要费用")
    unknown_items: List[str] = Field(default_factory=list, description="仍需实时确认的费用项")
    user_budget_limit: Optional[float] = Field(default=None, ge=0, description="用户预算上限")
    within_budget: Optional[bool] = Field(default=None, description="完整费用可计算时才判定")


class TripPlan(BaseModel):
    """旅行计划"""
    city: str = Field(..., description="目的地城市")
    start_date: str = Field(..., description="开始日期")
    end_date: str = Field(..., description="结束日期")
    days: List[DayPlan] = Field(..., description="每日行程")
    weather_info: List[WeatherInfo] = Field(default=[], description="天气信息")
    overall_suggestions: str = Field(..., description="总体建议")
    budget: Optional[Budget] = Field(default=None, description="预算信息")
    sources: List[SourceInfo] = Field(default_factory=list, description="本次规划使用的数据来源")
    validation_issues: List[str] = Field(default_factory=list, description="仍需用户确认的数据问题")
    adults: int = Field(default=1, ge=1, description="成人数")
    children: int = Field(default=0, ge=0, description="儿童数")
    requested_budget: Optional[float] = Field(default=None, ge=0, description="用户请求的预算上限")
    applied_constraints: List[str] = Field(default_factory=list, description="已结构化应用的用户约束")


class TripPlanResponse(BaseModel):
    """旅行计划响应"""
    success: bool = Field(..., description="是否成功")
    message: str = Field(default="", description="消息")
    data: Optional[TripPlan] = Field(default=None, description="旅行计划数据")


class POIInfo(BaseModel):
    """POI信息"""
    id: str = Field(..., description="POI ID")
    name: str = Field(..., description="名称")
    type: str = Field(..., description="类型")
    address: str = Field(..., description="地址")
    location: Location = Field(..., description="经纬度坐标")
    tel: Optional[str] = Field(default=None, description="电话")


class POISearchResponse(BaseModel):
    """POI搜索响应"""
    success: bool = Field(..., description="是否成功")
    message: str = Field(default="", description="消息")
    data: List[POIInfo] = Field(default=[], description="POI列表")


class RouteInfo(BaseModel):
    """路线信息"""
    distance: float = Field(..., description="距离(米)")
    duration: int = Field(..., description="时间(秒)")
    route_type: str = Field(..., description="路线类型")
    description: str = Field(..., description="路线描述")
    transfers: int = Field(default=0, ge=0, description="换乘次数")
    walking_distance: float = Field(default=0, ge=0, description="步行距离(米)")
    steps: List[str] = Field(default_factory=list, description="主要路线步骤")


class RouteResponse(BaseModel):
    """路线规划响应"""
    success: bool = Field(..., description="是否成功")
    message: str = Field(default="", description="消息")
    data: Optional[RouteInfo] = Field(default=None, description="路线信息")


class WeatherResponse(BaseModel):
    """天气查询响应"""
    success: bool = Field(..., description="是否成功")
    message: str = Field(default="", description="消息")
    data: List[WeatherInfo] = Field(default=[], description="天气信息")


# ============ 错误响应 ============

class ErrorResponse(BaseModel):
    """错误响应"""
    success: bool = Field(default=False, description="是否成功")
    message: str = Field(..., description="错误消息")
    error_code: Optional[str] = Field(default=None, description="错误代码")


# ============ 飞猪 + 高德统一出行推荐 ============

class IntercityOption(BaseModel):
    id: str
    mode: Literal["flight", "train"]
    number: str = ""
    carrier: str = ""
    origin_hub: str
    destination_hub: str
    departure_time: str = ""
    arrival_time: str = ""
    duration_minutes: Optional[int] = Field(default=None, ge=0)
    transfers: int = Field(default=0, ge=0)
    price: Optional[float] = Field(default=None, ge=0)
    currency: str = "CNY"
    jump_url: Optional[str] = None
    source: str = "飞猪"
    direction: Literal["outbound", "return"] = "outbound"
    travel_date: str = ""

    @field_validator("jump_url")
    @classmethod
    def https_jump_url(cls, value: Optional[str]) -> Optional[str]:
        if value and not value.lower().startswith("https://"):
            return None
        return value


class RouteLeg(BaseModel):
    origin: str
    destination: str
    origin_location: Optional[Location] = None
    destination_location: Optional[Location] = None
    mode: Literal["walking", "driving", "transit"]
    distance_meters: float = Field(default=0, ge=0)
    duration_minutes: int = Field(default=0, ge=0)
    transfers: int = Field(default=0, ge=0)
    walking_distance_meters: float = Field(default=0, ge=0)
    description: str = ""
    steps: List[str] = Field(default_factory=list)


class TravelProduct(BaseModel):
    id: str
    category: Literal["hotel", "attraction", "product"]
    name: str
    city: str = ""
    address: str = ""
    price: Optional[float] = Field(default=None, ge=0)
    currency: str = "CNY"
    rating: Optional[float] = Field(default=None, ge=0)
    image_url: Optional[str] = None
    jump_url: Optional[str] = None
    source: str = "飞猪"
    updated_at: str

    @field_validator("jump_url", "image_url")
    @classmethod
    def https_urls_only(cls, value: Optional[str]) -> Optional[str]:
        if value and not value.lower().startswith("https://"):
            return None
        return value


class TravelRecommendationCard(BaseModel):
    strategy: Literal["budget", "balanced", "fast"]
    title: str
    reason: str
    intercity: IntercityOption
    return_intercity: Optional[IntercityOption] = None
    first_mile: Optional[RouteLeg] = None
    last_mile: Optional[RouteLeg] = None
    return_first_mile: Optional[RouteLeg] = None
    return_last_mile: Optional[RouteLeg] = None
    destination_routes: List[RouteLeg] = Field(default_factory=list)
    hotel: Optional[TravelProduct] = None
    hotel_alternatives: List[TravelProduct] = Field(default_factory=list)
    attractions: List[TravelProduct] = Field(default_factory=list)
    products: List[TravelProduct] = Field(default_factory=list)
    known_total_price: Optional[float] = Field(default=None, ge=0)
    total_duration_minutes: Optional[int] = Field(default=None, ge=0)
    outbound_total_duration_minutes: Optional[int] = Field(default=None, ge=0)
    return_total_duration_minutes: Optional[int] = Field(default=None, ge=0)
    buffer_minutes: int = Field(default=0, ge=0)
    return_buffer_minutes: int = Field(default=0, ge=0)
    hotel_nights: int = Field(default=0, ge=0)
    warnings: List[str] = Field(default_factory=list)


class TravelRecommendationResponse(BaseModel):
    success: bool = True
    criteria: TravelRecommendationRequest
    cards: List[TravelRecommendationCard]
    fetched_at: str
    partial_failures: List[str] = Field(default_factory=list)
    message: str = ""


# ============ 对话会话模型 ============

class ConversationMessageRequest(BaseModel):
    """匿名会话中的一条用户输入。"""
    content: str = Field(..., min_length=1, max_length=4000)
    location: Optional[UserLocation] = None


class ConversationMessage(BaseModel):
    id: int
    role: str = Field(..., pattern="^(user|assistant|system)$")
    content: str
    created_at: str
    plan_version: Optional[int] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ConversationSummary(BaseModel):
    id: str
    title: str
    updated_at: str
    message_count: int


class ConversationDetail(BaseModel):
    id: str
    title: str
    summary: str = ""
    messages: List[ConversationMessage] = Field(default_factory=list)
    current_plan: Optional[TripPlan] = None
    current_plan_version: int = 0


class ConversationCreateResponse(BaseModel):
    conversation: ConversationDetail


# ============ RAG 与长期记忆模型 ============

class KnowledgeSource(BaseModel):
    document_id: str
    title: str
    source_url: Optional[str] = None
    source_urls: List[str] = Field(default_factory=list)
    source_dataset: Optional[str] = None
    record_type: Optional[str] = None
    license: Optional[str] = None
    rights_status: Optional[str] = None
    reliability: Optional[Literal["verified", "unverified", "private"]] = None
    reference_notice: Optional[str] = None
    verified_at: Optional[str] = None
    dataset_revision: Optional[str] = None
    updated_at: str
    excerpt: str
    score: float = 0.0


class KnowledgeDocumentCreate(BaseModel):
    title: str = Field(..., min_length=1, max_length=160)
    content: str = Field(..., min_length=20, max_length=200000)
    city: Optional[str] = Field(default=None, max_length=60)
    source_url: Optional[str] = Field(default=None, max_length=1000)
    source_urls: List[str] = Field(default_factory=list)
    source_dataset: Optional[str] = Field(default="manual", max_length=100)
    record_type: Optional[str] = Field(default="guide", max_length=80)
    license: str = Field(..., min_length=1, max_length=120)
    rights_status: str = Field(default="verified", max_length=40)
    published_at: Optional[str] = None
    verified_at: Optional[str] = None
    expiry_at: Optional[str] = None
    dataset_revision: Optional[str] = Field(default=None, max_length=160)


class KnowledgeDocument(BaseModel):
    id: str
    title: str
    scope: str
    city: Optional[str] = None
    source_url: Optional[str] = None
    source_urls: List[str] = Field(default_factory=list)
    source_dataset: Optional[str] = None
    record_type: Optional[str] = None
    license: Optional[str] = None
    rights_status: Optional[str] = None
    metadata_hash: Optional[str] = None
    verified_at: Optional[str] = None
    dataset_revision: Optional[str] = None
    updated_at: str
    expiry_at: Optional[str] = None
    chunk_count: int


class MemoryItem(BaseModel):
    id: str
    key: str
    value: str
    category: str
    source_message_id: Optional[int] = None
    updated_at: str

