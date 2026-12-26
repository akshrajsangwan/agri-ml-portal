from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Agri ML Portal", layout="wide")

project_dir = Path(__file__).resolve().parent.parent
artifacts_dir = project_dir / "artifacts"


@st.cache_resource
def load_model(filename: str):
    path = artifacts_dir / filename
    if not path.exists():
        return None
    return joblib.load(path)


def check_fertilizer_balance(n_kg_ha: float, p2o5_kg_ha: float, k2o_kg_ha: float):
    if k2o_kg_ha <= 0:
        return "Invalid", "N/A", ["K2O must be greater than 0 to compute the N:P:K ratio."]
    n_ratio = n_kg_ha / k2o_kg_ha
    p_ratio = p2o5_kg_ha / k2o_kg_ha
    flags = []
    if n_ratio > 5.0:
        flags.append("High Nitrogen relative to Potash (reduce urea or boost K2O).")
    elif n_ratio < 3.0:
        flags.append("Low Nitrogen relative to Potash.")
    if p_ratio > 2.5:
        flags.append("High Phosphate relative to Potash.")
    elif p_ratio < 1.5:
        flags.append("Low Phosphate relative to Potash.")
    status = "Balanced" if not flags else "Imbalanced"
    advisory = flags if flags else ["Close to the ICAR 4:2:1 national balance benchmark."]
    return status, f"{n_ratio:.2f} : {p_ratio:.2f} : 1.00", advisory


st.title("Agri ML Portal")
st.caption("Soil crop recommendation, district yield prediction, rainfall forecast, and NPK balance advisory.")

tab1, tab2, tab3, tab4 = st.tabs([
    "Crop Recommendation",
    "District Yield Prediction",
    "Monthly Rainfall Forecast",
    "Fertilizer NPK Balance",
])

# --- Tab 1: Crop Recommendation ---
with tab1:
    st.subheader("Top-K Soil Crop Recommendation")
    crop_model = load_model("crop_rec_logreg_tuned.joblib")
    if crop_model is None:
        st.warning("Model file `artifacts/crop_rec_logreg_tuned.joblib` not found. Run `01_crop_recommendation.ipynb` first.")
    else:
        c1, c2, c3 = st.columns(3)
        ph = c1.number_input("Soil pH", 3.5, 10.0, 7.2, 0.1)
        oc = c1.number_input("Organic Carbon (OC %)", 0.0, 5.0, 0.65, 0.05)
        n_val = c1.number_input("Nitrogen (N)", 0.0, 1000.0, 210.0, 5.0)
        p_val = c1.number_input("Phosphorus (P)", 0.0, 200.0, 18.0, 1.0)

        k_val = c2.number_input("Potassium (K)", 0.0, 1500.0, 320.0, 10.0)
        s_val = c2.number_input("Sulphur (S)", 0.0, 100.0, 15.0, 1.0)
        zn_val = c2.number_input("Zinc (Zn)", 0.0, 20.0, 0.8, 0.1)
        b_val = c2.number_input("Boron (B)", 0.0, 10.0, 0.6, 0.1)

        fe_val = c3.number_input("Iron (Fe)", 0.0, 50.0, 4.5, 0.2)
        mn_val = c3.number_input("Manganese (Mn)", 0.0, 50.0, 6.0, 0.2)
        cu_val = c3.number_input("Copper (Cu)", 0.0, 20.0, 1.2, 0.1)
        top_k = c3.slider("Top-K crops", 1, 5, 3)

        if st.button("Recommend Crops"):
            soil_df = pd.DataFrame([{
                "Ph": ph, "OC": oc, "N": n_val, "P": p_val, "K": k_val,
                "S": s_val, "Zn": zn_val, "B": b_val, "Fe": fe_val, "Mn": mn_val, "Cu": cu_val,
            }])
            probs = crop_model.predict_proba(soil_df)[0]
            top_idx = np.argsort(probs)[::-1][:top_k]
            res_df = pd.DataFrame({
                "Rank": range(1, top_k + 1),
                "Crop": crop_model.classes_[top_idx],
                "Probability": np.round(probs[top_idx], 4),
            })
            st.dataframe(res_df, use_container_width=True, hide_index=True)

# --- Tab 2: District Yield Prediction ---
with tab2:
    st.subheader("District Crop Yield Prediction")
    yield_model = load_model("yield_pred_ridge_tuned.joblib")
    if yield_model is None:
        st.warning("Model file `artifacts/yield_pred_ridge_tuned.joblib` not found. Run `03_yield_prediction.ipynb` first.")
    else:
        c1, c2, c3 = st.columns(3)
        state = c1.text_input("State", "Uttar Pradesh")
        area_ha = c1.number_input("Current Area (ha)", 1.0, 5000000.0, 250000.0, 1000.0)
        area_lag1 = c1.number_input("Previous Year Area (ha)", 1.0, 5000000.0, 245000.0, 1000.0)
        yield_lag1 = c1.number_input("Previous Year Yield (t/ha)", 0.0, 5000.0, 3.2, 0.1)

        rain_ann = c2.number_input("Prev Year Annual Rain (mm)", 100.0, 3000.0, 1150.0, 10.0)
        rain_win = c2.number_input("Prev Year Winter Rain (mm)", 0.0, 500.0, 40.0, 5.0)
        rain_pre = c2.number_input("Prev Year Pre-Monsoon Rain (mm)", 0.0, 800.0, 130.0, 5.0)
        rain_mon = c2.number_input("Prev Year Monsoon Rain (mm)", 100.0, 2000.0, 860.0, 10.0)

        rain_post = c3.number_input("Prev Year Post-Monsoon Rain (mm)", 0.0, 800.0, 120.0, 5.0)
        n_lag1 = c3.number_input("Prev Year N Intensity (kg/ha)", 0.0, 300.0, 120.0, 1.0)
        p_lag1 = c3.number_input("Prev Year P2O5 Intensity (kg/ha)", 0.0, 150.0, 48.0, 1.0)
        k_lag1 = c3.number_input("Prev Year K2O Intensity (kg/ha)", 0.0, 100.0, 15.0, 1.0)

        if st.button("Predict District Yield"):
            row = pd.DataFrame([{
                "area_ha": area_ha,
                "area_ha_lag1": area_lag1,
                "yield_t_ha_lag1": yield_lag1,
                "has_lag1": 1,
                "rain_annual_mm_lag1": rain_ann,
                "rain_winter_mm_lag1": rain_win,
                "rain_premonsoon_mm_lag1": rain_pre,
                "rain_monsoon_mm_lag1": rain_mon,
                "rain_postmonsoon_mm_lag1": rain_post,
                "n_kg_ha_lag1": n_lag1,
                "p2o5_kg_ha_lag1": p_lag1,
                "k2o_kg_ha_lag1": k_lag1,
                "state": state,
            }])
            pred_log = yield_model.predict(row)[0]
            pred_t_ha = float(np.expm1(max(pred_log, 0.0)))
            st.metric("Predicted District Yield", f"{pred_t_ha:.2f} t/ha")

# --- Tab 3: Monthly Rainfall Forecast ---
with tab3:
    st.subheader("All-India Monthly Rainfall Forecast")
    rain_model = load_model("rainfall_model_tuned.joblib")
    if rain_model is None:
        st.warning("Model file `artifacts/rainfall_model_tuned.joblib` not found. Run `04_rainfall_analysis.ipynb` first.")
    else:
        c1, c2 = st.columns(2)
        month = c1.selectbox("Target Month (1=Jan ... 12=Dec)", list(range(1, 13)), index=6)
        r_lag1 = c1.number_input("Rainfall t-1 (mm)", 0.0, 600.0, 170.0, 5.0)
        r_lag2 = c1.number_input("Rainfall t-2 (mm)", 0.0, 600.0, 55.0, 5.0)
        r_lag3 = c1.number_input("Rainfall t-3 (mm)", 0.0, 600.0, 40.0, 5.0)

        r_lag12 = c2.number_input("Same Month Last Year t-12 (mm)", 0.0, 600.0, 275.0, 5.0)
        r_roll3 = c2.number_input("Past 3-Month Avg Rainfall (mm)", 0.0, 600.0, 88.0, 5.0)
        r_roll12 = c2.number_input("Past 12-Month Avg Rainfall (mm)", 0.0, 300.0, 96.0, 2.0)

        if st.button("Forecast Monthly Rainfall"):
            row = pd.DataFrame([{
                "rain_lag1": r_lag1,
                "rain_lag2": r_lag2,
                "rain_lag3": r_lag3,
                "rain_lag12": r_lag12,
                "rain_roll3_mean": r_roll3,
                "rain_roll12_mean": r_roll12,
                "month_sin": np.sin(2 * np.pi * month / 12.0),
                "month_cos": np.cos(2 * np.pi * month / 12.0),
                "month": month,
            }])
            pred_mm = float(max(rain_model.predict(row)[0], 0.0))
            st.metric("Predicted Monthly Rainfall", f"{pred_mm:.1f} mm")

# --- Tab 4: Fertilizer NPK Balance ---
with tab4:
    st.subheader("NPK Fertilizer Balance Check (ICAR 4 : 2 : 1 Benchmark)")
    c1, c2, c3 = st.columns(3)
    n_dose = c1.number_input("Nitrogen N (kg/ha)", 0.0, 400.0, 131.8, 1.0)
    p_dose = c2.number_input("Phosphate P2O5 (kg/ha)", 0.0, 200.0, 50.0, 1.0)
    k_dose = c3.number_input("Potash K2O (kg/ha)", 0.0, 200.0, 14.2, 1.0)

    if st.button("Check NPK Balance"):
        status, ratio_str, advisory = check_fertilizer_balance(n_dose, p_dose, k_dose)
        st.metric("Observed N : P2O5 : K2O Ratio", ratio_str, delta=f"Status: {status}")
        for note in advisory:
            st.write(f"- {note}")
