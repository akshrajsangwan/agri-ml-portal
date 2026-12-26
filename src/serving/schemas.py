from pydantic import BaseModel, Field


class CropRecommendationRequest(BaseModel):
    Ph: float = Field(..., ge=0.0, le=14.0)
    OC: float = Field(..., ge=0.0)
    N: float = Field(..., ge=0.0)
    P: float = Field(..., ge=0.0)
    K: float = Field(..., ge=0.0)
    S: float = Field(..., ge=0.0)
    Zn: float = Field(..., ge=0.0)
    B: float = Field(..., ge=0.0)
    Fe: float = Field(..., ge=0.0)
    Mn: float = Field(..., ge=0.0)
    Cu: float = Field(..., ge=0.0)
    top_k: int = Field(default=3, ge=1, le=10)


class CropOption(BaseModel):
    crop: str
    probability: float


class CropRecommendationResponse(BaseModel):
    top_k: list[CropOption]


class DistrictYieldRequest(BaseModel):
    state: str = Field(..., min_length=2)
    area_ha: float = Field(..., gt=0.0)
    area_ha_lag1: float = Field(..., gt=0.0)
    yield_t_ha_lag1: float = Field(..., ge=0.0)
    has_lag1: int = Field(default=1, ge=0, le=1)
    rain_annual_mm_lag1: float = Field(..., ge=0.0)
    rain_winter_mm_lag1: float = Field(..., ge=0.0)
    rain_premonsoon_mm_lag1: float = Field(..., ge=0.0)
    rain_monsoon_mm_lag1: float = Field(..., ge=0.0)
    rain_postmonsoon_mm_lag1: float = Field(..., ge=0.0)
    n_kg_ha_lag1: float = Field(..., ge=0.0)
    p2o5_kg_ha_lag1: float = Field(..., ge=0.0)
    k2o_kg_ha_lag1: float = Field(..., ge=0.0)


class DistrictYieldResponse(BaseModel):
    predicted_yield_t_ha: float


class MonthlyRainfallRequest(BaseModel):
    month: int = Field(..., ge=1, le=12)
    rain_lag1: float = Field(..., ge=0.0)
    rain_lag2: float = Field(..., ge=0.0)
    rain_lag3: float = Field(..., ge=0.0)
    rain_lag12: float = Field(..., ge=0.0)
    rain_roll3_mean: float = Field(..., ge=0.0)
    rain_roll12_mean: float = Field(..., ge=0.0)


class MonthlyRainfallResponse(BaseModel):
    predicted_rain_mm: float


class FertilizerBalanceRequest(BaseModel):
    n_kg_ha: float = Field(..., ge=0.0)
    p2o5_kg_ha: float = Field(..., ge=0.0)
    k2o_kg_ha: float = Field(..., gt=0.0)


class FertilizerBalanceResponse(BaseModel):
    ratio_n_p_k: str
    icar_benchmark: str
    status: str
    advisory: list[str]


class MacroCropYieldRequest(BaseModel):
    crop_item: str = Field(..., min_length=2)
    area_ha: float = Field(..., gt=0.0)
    area_ha_lag1: float = Field(..., gt=0.0)
    yield_t_ha_lag1: float = Field(..., ge=0.0)
    n_kg_ha_lag1: float = Field(..., ge=0.0)
    p2o5_kg_ha_lag1: float = Field(..., ge=0.0)
    k2o_kg_ha_lag1: float = Field(..., gt=0.0)
    rain_annual_mm_lag1: float = Field(..., ge=0.0)
    rain_monsoon_mm_lag1: float = Field(..., ge=0.0)


class MacroCropYieldResponse(BaseModel):
    predicted_yield_t_ha: float
