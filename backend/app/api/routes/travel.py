"""Unified Fliggy + Amap travel recommendations."""

from fastapi import APIRouter, HTTPException
from fastapi.concurrency import run_in_threadpool

from ...models.schemas import TravelRecommendationRequest, TravelRecommendationResponse
from ...services.travel_recommendation_service import TravelRecommendationError, get_travel_recommendation_service


router = APIRouter(prefix="/travel", tags=["统一出行推荐"])


@router.post("/recommendations", response_model=TravelRecommendationResponse, summary="生成门到门出行推荐")
async def recommend_travel(request: TravelRecommendationRequest):
    try:
        return await run_in_threadpool(get_travel_recommendation_service().recommend, request)
    except TravelRecommendationError as exc:
        raise HTTPException(status_code=502, detail={"message": str(exc), "error_code": exc.code}) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail={"message": "统一出行推荐暂时不可用，请稍后重试。", "error_code": "TRAVEL_RECOMMENDATION_FAILED"}) from exc
