from fastapi.testclient import TestClient
from src.serving.app import app

client = TestClient(app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert all(data["models_loaded"].values())


def test_predict_crop():
    payload = {
        "Ph": 7.2, "OC": 0.65, "N": 210.0, "P": 18.0, "K": 320.0,
        "S": 15.0, "Zn": 0.8, "B": 0.6, "Fe": 4.5, "Mn": 6.0, "Cu": 1.2,
        "top_k": 3,
    }
    resp = client.post("/predict/crop", json=payload)
    assert resp.status_code == 200
    items = resp.json()["top_k"]
    assert len(items) == 3
    assert items[0]["probability"] >= items[1]["probability"]


def test_predict_district_yield():
    payload = {
        "state": "Uttar Pradesh",
        "area_ha": 250000.0,
        "area_ha_lag1": 245000.0,
        "yield_t_ha_lag1": 3.2,
        "has_lag1": 1,
        "rain_annual_mm_lag1": 1150.0,
        "rain_winter_mm_lag1": 40.0,
        "rain_premonsoon_mm_lag1": 130.0,
        "rain_monsoon_mm_lag1": 860.0,
        "rain_postmonsoon_mm_lag1": 120.0,
        "n_kg_ha_lag1": 120.0,
        "p2o5_kg_ha_lag1": 48.0,
        "k2o_kg_ha_lag1": 15.0,
    }
    resp = client.post("/predict/yield", json=payload)
    assert resp.status_code == 200
    assert resp.json()["predicted_yield_t_ha"] > 0


def test_predict_rainfall():
    payload = {
        "month": 7,
        "rain_lag1": 170.0,
        "rain_lag2": 55.0,
        "rain_lag3": 40.0,
        "rain_lag12": 275.0,
        "rain_roll3_mean": 88.0,
        "rain_roll12_mean": 96.0,
    }
    resp = client.post("/predict/rainfall", json=payload)
    assert resp.status_code == 200
    assert resp.json()["predicted_rain_mm"] > 0


def test_fertilizer_balance_and_macro_yield():
    bal = client.post(
        "/advisory/fertilizer-balance",
        json={"n_kg_ha": 120.0, "p2o5_kg_ha": 60.0, "k2o_kg_ha": 30.0},
    )
    assert bal.status_code == 200
    assert bal.json()["status"] == "Balanced"

    macro = client.post(
        "/predict/macro-yield",
        json={
            "crop_item": "Rice",
            "area_ha": 45000000.0,
            "area_ha_lag1": 44500000.0,
            "yield_t_ha_lag1": 4.2,
            "n_kg_ha_lag1": 121.5,
            "p2o5_kg_ha_lag1": 49.3,
            "k2o_kg_ha_lag1": 11.2,
            "rain_annual_mm_lag1": 1100.0,
            "rain_monsoon_mm_lag1": 820.0,
        },
    )
    assert macro.status_code == 200
    assert macro.json()["predicted_yield_t_ha"] > 0
