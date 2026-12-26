from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException

from src.serving.schemas import (
    CropOption,
    CropRecommendationRequest,
    CropRecommendationResponse,
    DistrictYieldRequest,
    DistrictYieldResponse,
    FertilizerBalanceRequest,
    FertilizerBalanceResponse,
    MacroCropYieldRequest,
    MacroCropYieldResponse,
    MonthlyRainfallRequest,
    MonthlyRainfallResponse,
)

project_dir = Path(__file__).resolve().parents[2]
artifacts_dir = project_dir / "artifacts"

MODEL_FILES = {
    "crop_rec": "crop_rec_logreg_tuned.joblib",
    "district_yield": "yield_pred_ridge_tuned.joblib",
    "rainfall": "rainfall_model_tuned.joblib",
    "macro_yield": "fertilizer_yield_model_tuned.joblib",
}

loaded_models = {}
for key, filename in MODEL_FILES.items():
    model_path = artifacts_dir / filename
    if model_path.exists():
        loaded_models[key] = joblib.load(model_path)

app = FastAPI(
    title="Agri-ML Portal API",
    version="1.0.0",
    description="REST API serving the trained scikit-learn pipelines from notebooks 01-05.",
)


def get_model_or_503(key: str):
    model = loaded_models.get(key)
    if model is None:
        raise HTTPException(
            status_code=503,
            detail=f"Model '{MODEL_FILES[key]}' is not available. Run the corresponding notebook first.",
        )
    return model


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "models_loaded": {key: (key in loaded_models) for key in MODEL_FILES},
    }


@app.post("/predict/crop", response_model=CropRecommendationResponse)
def predict_crop(payload: CropRecommendationRequest):
    model = get_model_or_503("crop_rec")
    soil_row = pd.DataFrame([{
        "Ph": payload.Ph,
        "OC": payload.OC,
        "N": payload.N,
        "P": payload.P,
        "K": payload.K,
        "S": payload.S,
        "Zn": payload.Zn,
        "B": payload.B,
        "Fe": payload.Fe,
        "Mn": payload.Mn,
        "Cu": payload.Cu,
    }])
    probs = model.predict_proba(soil_row)[0]
    top_idx = np.argsort(probs)[::-1][: payload.top_k]
    options = [
        CropOption(crop=str(model.classes_[i]), probability=round(float(probs[i]), 4))
        for i in top_idx
    ]
    return CropRecommendationResponse(top_k=options)


@app.post("/predict/yield", response_model=DistrictYieldResponse)
def predict_district_yield(payload: DistrictYieldRequest):
    model = get_model_or_503("district_yield")
    row = pd.DataFrame([payload.model_dump()])
    pred_log = float(model.predict(row)[0])
    pred_t_ha = float(np.expm1(max(pred_log, 0.0)))
    return DistrictYieldResponse(predicted_yield_t_ha=round(pred_t_ha, 4))


@app.post("/predict/rainfall", response_model=MonthlyRainfallResponse)
def predict_monthly_rainfall(payload: MonthlyRainfallRequest):
    model = get_model_or_503("rainfall")
    row = pd.DataFrame([{
        "rain_lag1": payload.rain_lag1,
        "rain_lag2": payload.rain_lag2,
        "rain_lag3": payload.rain_lag3,
        "rain_lag12": payload.rain_lag12,
        "rain_roll3_mean": payload.rain_roll3_mean,
        "rain_roll12_mean": payload.rain_roll12_mean,
        "month_sin": np.sin(2 * np.pi * payload.month / 12.0),
        "month_cos": np.cos(2 * np.pi * payload.month / 12.0),
        "month": payload.month,
    }])
    pred_mm = float(max(model.predict(row)[0], 0.0))
    return MonthlyRainfallResponse(predicted_rain_mm=round(pred_mm, 2))


@app.post("/advisory/fertilizer-balance", response_model=FertilizerBalanceResponse)
def fertilizer_balance(payload: FertilizerBalanceRequest):
    n_ratio = payload.n_kg_ha / payload.k2o_kg_ha
    p_ratio = payload.p2o5_kg_ha / payload.k2o_kg_ha
    flags = []
    if n_ratio > 5.0:
        flags.append("High Nitrogen relative to Potash (reduce urea or boost K2O).")
    elif n_ratio < 3.0:
        flags.append("Low Nitrogen relative to Potash.")
    if p_ratio > 2.5:
        flags.append("High Phosphate relative to Potash.")
    elif p_ratio < 1.5:
        flags.append("Low Phosphate relative to Potash.")

    return FertilizerBalanceResponse(
        ratio_n_p_k=f"{n_ratio:.2f} : {p_ratio:.2f} : 1.00",
        icar_benchmark="4.00 : 2.00 : 1.00",
        status="Balanced" if not flags else "Imbalanced",
        advisory=flags if flags else ["Close to the ICAR 4:2:1 national balance benchmark."],
    )


@app.post("/predict/macro-yield", response_model=MacroCropYieldResponse)
def predict_macro_crop_yield(payload: MacroCropYieldRequest):
    model = get_model_or_503("macro_yield")
    total_npk = payload.n_kg_ha_lag1 + payload.p2o5_kg_ha_lag1 + payload.k2o_kg_ha_lag1
    n_to_k = payload.n_kg_ha_lag1 / payload.k2o_kg_ha_lag1
    row = pd.DataFrame([{
        "area_ha": payload.area_ha,
        "area_ha_lag1": payload.area_ha_lag1,
        "yield_t_ha_lag1": payload.yield_t_ha_lag1,
        "n_kg_ha_lag1": payload.n_kg_ha_lag1,
        "p2o5_kg_ha_lag1": payload.p2o5_kg_ha_lag1,
        "k2o_kg_ha_lag1": payload.k2o_kg_ha_lag1,
        "total_npk_kg_ha_lag1": total_npk,
        "n_to_k_ratio_lag1": n_to_k,
        "rain_annual_mm_lag1": payload.rain_annual_mm_lag1,
        "rain_monsoon_mm_lag1": payload.rain_monsoon_mm_lag1,
        "crop_item": payload.crop_item,
    }])
    pred_log = float(model.predict(row)[0])
    pred_t_ha = float(np.expm1(max(pred_log, 0.0)))
    return MacroCropYieldResponse(predicted_yield_t_ha=round(pred_t_ha, 4))
