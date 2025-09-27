# app.py
"""
AI-Driven LCA Prototype (Streamlit)
Complete updated version with fixed train_model function.
"""

import streamlit as st
import pandas as pd
import numpy as np
import io
import base64
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
import plotly.express as px

# ----------------------------
# Helpers
# ----------------------------

def generate_synthetic_data(n=1000, random_state=42):
    rng = np.random.RandomState(random_state)
    energy_kwh_per_t = rng.normal(loc=200, scale=80, size=n).clip(10, 2000)
    water_l_per_t = rng.normal(loc=5000, scale=2500, size=n).clip(50, 200000)
    co2_kg_per_t = rng.normal(loc=1000, scale=500, size=n).clip(10, 10000)
    waste_kg_per_t = rng.normal(loc=300, scale=150, size=n).clip(0, 5000)
    recycling_pct = rng.uniform(low=0, high=100, size=n)
    renewable_pct = rng.uniform(low=0, high=100, size=n)

    norm_co2 = co2_kg_per_t / (co2_kg_per_t.max() + 1)
    norm_energy = energy_kwh_per_t / (energy_kwh_per_t.max() + 1)
    norm_water = water_l_per_t / (water_l_per_t.max() + 1)
    norm_waste = waste_kg_per_t / (waste_kg_per_t.max() + 1)

    raw_score = (
        0.35 * (1 - norm_co2) +
        0.25 * (1 - norm_energy) +
        0.15 * (1 - norm_water) +
        0.10 * (1 - norm_waste) +
        0.10 * (recycling_pct / 100.0) +
        0.05 * (renewable_pct / 100.0)
    )

    sustainability_score = (raw_score - raw_score.min()) / (raw_score.max() - raw_score.min()) * 100
    df = pd.DataFrame({
        "energy_kwh_per_t": energy_kwh_per_t,
        "water_l_per_t": water_l_per_t,
        "co2_kg_per_t": co2_kg_per_t,
        "waste_kg_per_t": waste_kg_per_t,
        "recycling_pct": recycling_pct,
        "renewable_pct": renewable_pct,
        "sustainability_score": sustainability_score
    })
    return df

def train_model(df):
    """Fixed train_model function."""
    features = ["energy_kwh_per_t", "water_l_per_t", "co2_kg_per_t", "waste_kg_per_t", "recycling_pct", "renewable_pct"]
    X = df[features]
    y = df["sustainability_score"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)
    model = RandomForestRegressor(n_estimators=150, random_state=1)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    return model, features, r2, rmse

def predict_score(model, features, record):
    X = pd.DataFrame([record], columns=features)
    pred = model.predict(X)[0]
    return float(np.clip(pred, 0, 100))

def to_csv_download(df, filename="lca_results.csv"):
    csv = df.to_csv(index=False).encode('utf-8')
    b64 = base64.b64encode(csv).decode()
    href = f"data:file/csv;base64,{b64}"
    return href

# ----------------------------
# Streamlit UI
# ----------------------------

st.set_page_config(page_title="AI-LCA Tool (Prototype)", layout="wide")
st.title("🔋 AI-Driven Life Cycle Assessment (LCA) — Prototype")

st.sidebar.header("Prototype Controls")
train_now = st.sidebar.checkbox("Train model on synthetic data", value=True)
model_state = {}

if train_now:
    st.sidebar.write("Training model on synthetic data...")
    df_synth = generate_synthetic_data(n=1200)
    model, features, r2, rmse = train_model(df_synth)
    model_state["model"] = model
    model_state["features"] = features
    st.sidebar.success(f"Model trained — R²: {r2:.2f}, RMSE: {rmse:.2f}")
else:
    st.sidebar.write("Using heuristic scoring function (no ML).")

st.sidebar.markdown("""
**Instructions**
1. Input process metrics manually or upload a CSV with columns:
`energy_kwh_per_t, water_l_per_t, co2_kg_per_t, waste_kg_per_t, recycling_pct, renewable_pct`
2. Submit to get a predicted Sustainability Score and dashboard.
""")

col1, col2 = st.columns([1, 2])

with col1:
    st.header("Input / Upload")
    with st.form("manual_input_form"):
        energy = st.number_input("Energy (kWh / ton)", min_value=0.0, value=200.0)
        water = st.number_input("Water (L / ton)", min_value=0.0, value=5000.0)
        co2 = st.number_input("CO₂ (kg / ton)", min_value=0.0, value=1000.0)
        waste = st.number_input("Waste (kg / ton)", min_value=0.0, value=300.0)
        recycling = st.slider("Recycling rate (%)", 0, 100, 20)
        renewable = st.slider("Renewable energy rate (%)", 0, 100, 10)
        submitted = st.form_submit_button("Run Assessment (manual)")

    st.subheader("Upload CSV (optional)")
    uploaded_file = st.file_uploader("Upload CSV file with required columns", type=["csv"])
    st.markdown("---")
    st.write("Sample dataset:")
    sample_df = generate_synthetic_data(n=5, random_state=10).drop(columns=["sustainability_score"])
    st.dataframe(sample_df)

with col2:
    st.header("Results & Dashboard")
    results_list = []

    if uploaded_file is not None:
        try:
            user_df = pd.read_csv(uploaded_file)
            required_cols = ["energy_kwh_per_t", "water_l_per_t", "co2_kg_per_t", "waste_kg_per_t", "recycling_pct", "renewable_pct"]
            missing = [c for c in required_cols if c not in user_df.columns]
            if missing:
                st.error(f"Missing columns: {missing}")
            else:
                if "model" in model_state:
                    preds = model.predict(user_df[model_state["features"]])
                    user_df["sustainability_score"] = np.clip(preds, 0, 100)
                else:
                    user_df["sustainability_score"] = (
                        100
                        - (user_df["co2_kg_per_t"] / (user_df["co2_kg_per_t"].max()+1) * 40)
                        - (user_df["energy_kwh_per_t"] / (user_df["energy_kwh_per_t"].max()+1) * 30)
                        - (user_df["water_l_per_t"] / (user_df["water_l_per_t"].max()+1) * 20)
                    ).clip(0, 100)
                st.dataframe(user_df.head(10))
                results_list.append(user_df)

                st.subheader("Overview Charts")
                fig1 = px.histogram(user_df, x="sustainability_score", nbins=20)
                st.plotly_chart(fig1)

                st.write("Top 3 entries:")
                st.dataframe(user_df.sort_values("sustainability_score", ascending=False).head(3))
                st.write("Bottom 3 entries:")
                st.dataframe(user_df.sort_values("sustainability_score").head(3))

                href = to_csv_download(user_df, filename="lca_results.csv")
                st.markdown(f"[Download CSV]({href})")
        except Exception as e:
            st.error(f"Error: {e}")

    if submitted:
        record = {
            "energy_kwh_per_t": float(energy),
            "water_l_per_t": float(water),
            "co2_kg_per_t": float(co2),
            "waste_kg_per_t": float(waste),
            "recycling_pct": float(recycling),
            "renewable_pct": float(renewable)
        }
        if "model" in model_state:
            pred_score = predict_score(model_state["model"], model_state["features"], record)
        else:
            est = (
                100
                - (record["co2_kg_per_t"] / (record["co2_kg_per_t"] + 1) * 40)
                - (record["energy_kwh_per_t"] / (record["energy_kwh_per_t"] + 1) * 30)
                - (record["water_l_per_t"] / (record["water_l_per_t"] + 1) * 20)
                + (record["recycling_pct"] * 0.1)
                + (record["renewable_pct"] * 0.05)
            )
            pred_score = float(np.clip(est, 0, 100))

        st.subheader("Predicted Sustainability Score")
        st.metric(label="Score (0 - 100)", value=f"{pred_score:.1f}")
        result_row = pd.DataFrame([{**record, "sustainability_score": pred_score}])
        results_list.append(result_row)

    if results_list:
        all_results = pd.concat(results_list, ignore_index=True)
        st.header("Combined Results Dashboard")
        st.metric("Records evaluated", len(all_results))
        fig = px.histogram(all_results, x="sustainability_score", nbins=20)
        st.plotly_chart(fig)
        csv_href = to_csv_download(all_results, filename="lca_combined_results.csv")
        st.markdown(f"[Download combined results CSV]({csv_href})")
