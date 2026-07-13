import sys
import os
from pathlib import Path
import requests
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

sys.path.append(str(Path(__file__).resolve().parent.parent))

API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Lung Cancer Survival Prediction",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.main-header {font-size: 3.5rem; font-weight: 700; color: #1f2937; margin-bottom: 0;}
.sub-header {color: #6b7280; font-size: 1rem; margin-top: 0;}
.metric-card {background: #f9fafb; padding: 1.2rem; border-radius: 12px; border: 1px solid #e5e7eb;}
.survive-badge {background:#dcfce7; color:#166534; padding:6px 14px; border-radius:999px; font-weight:600;}
.risk-badge {background:#fee2e2; color:#991b1b; padding:6px 14px; border-radius:999px; font-weight:600;}
</style>
""", unsafe_allow_html=True)


def api_available() -> bool:
    try:
        r = requests.get(f"{API_BASE_URL}/health", timeout=2)
        return r.status_code == 200
    except requests.exceptions.RequestException:
        return False


@st.cache_resource
def get_local_predictor():
    from src.models.predict import SurvivalPredictor
    return SurvivalPredictor.instance()


@st.cache_resource
def get_local_explainer():
    from src.explainability.shap_explainer import SurvivalExplainer
    return SurvivalExplainer()


def predict_via_api(payload: dict, explain: bool = False) -> dict:
    endpoint = "/predict/explain" if explain else "/predict"
    r = requests.post(f"{API_BASE_URL}{endpoint}", json=payload, timeout=15)
    r.raise_for_status()
    return r.json()


def predict_locally(payload: dict, explain: bool = False) -> dict:
    predictor = get_local_predictor()
    result = predictor.predict_single(payload)
    if explain:
        explainer = get_local_explainer()
        feature_frame = predictor.get_feature_frame_for_record(payload)
        result.update(explainer.explain_instance(feature_frame))
    return result


st.markdown('<p class="main-header">🫁 Lung Cancer Survival Prediction System</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">Clinical decision-support tool — ML-driven survival risk estimation '
    'with explainable AI. For research/demonstration purposes only, not a substitute for '
    'professional medical judgment.</p>',
    unsafe_allow_html=True,
)

backend_live = api_available()
with st.sidebar:
    st.header("⚙️ System Status")
    if backend_live:
        st.success(f"Connected to API\n\n`{API_BASE_URL}`")
    else:
        st.warning("API unreachable — using local in-process model")
    st.divider()
    st.header("ℹ️ About")
    st.write(
        "This tool predicts the probability that a lung-cancer patient survives "
        "treatment based on clinical and demographic features, using a model "
        "selected automatically from 6 candidates (LogReg, Random Forest, "
        "XGBoost, CatBoost, LightGBM, SVM) via ROC-AUC on a held-out test set."
    )
    show_explanation = st.checkbox("Show SHAP explanation", value=True)

st.divider()

st.subheader("Patient Information")

col1, col2, col3 = st.columns(3)
with col1:
    age = st.number_input("Age", min_value=0, max_value=110, value=65)
    gender = st.selectbox("Gender", ["male", "female"])
    country = st.text_input("Country", value="USA")
    cancer_stage = st.selectbox("Cancer Stage", ["Stage I", "Stage II", "Stage III", "Stage IV"], index=2)
    smoking_status = st.selectbox(
        "Smoking Status", ["never smoked", "former smoker", "current smoker", "passive smoker"]
    )

with col2:
    bmi = st.number_input("BMI", min_value=10.0, max_value=70.0, value=25.0, step=0.1)
    cholesterol_level = st.number_input("Cholesterol Level", min_value=80.0, max_value=500.0, value=200.0)
    treatment_type = st.selectbox("Treatment Type", ["surgery", "chemotherapy", "radiation", "combined"])
    diagnosis_date = st.date_input("Diagnosis Date", value=pd.Timestamp("2021-03-15"))
    end_treatment_date = st.date_input("End of Treatment Date", value=pd.Timestamp("2021-11-20"))

with col3:
    family_history = st.radio("Family History of Cancer", ["yes", "no"], horizontal=True)
    hypertension = st.radio("Hypertension", ["yes", "no"], horizontal=True)
    asthma = st.radio("Asthma", ["yes", "no"], horizontal=True)
    cirrhosis = st.radio("Cirrhosis", ["yes", "no"], horizontal=True)
    other_cancer = st.radio("Other Cancer History", ["yes", "no"], horizontal=True)

predict_clicked = st.button("🔬 Predict Survival", type="primary", use_container_width=True)

st.divider()

if predict_clicked:
    payload = {
        "age": int(age), "gender": gender, "country": country,
        "diagnosis_date": str(diagnosis_date), "cancer_stage": cancer_stage,
        "family_history": family_history, "smoking_status": smoking_status,
        "bmi": float(bmi), "cholesterol_level": float(cholesterol_level),
        "hypertension": hypertension, "asthma": asthma, "cirrhosis": cirrhosis,
        "other_cancer": other_cancer, "treatment_type": treatment_type,
        "end_treatment_date": str(end_treatment_date),
    }

    if end_treatment_date < diagnosis_date:
        st.error("End of treatment date must be on or after the diagnosis date.")
        st.stop()

    with st.spinner("Running prediction..."):
        try:
            if backend_live:
                result = predict_via_api(payload, explain=show_explanation)
            else:
                result = predict_locally(payload, explain=show_explanation)
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.stop()

    survived = result["prediction"] == "survived"
    prob = result["survival_probability"]

    st.subheader("Prediction Result")
    r1, r2, r3 = st.columns([1, 1, 2])
    with r1:
        badge_class = "survive-badge" if survived else "risk-badge"
        label = "Likely to Survive" if survived else "High Risk"
        st.markdown(f'<span class="{badge_class}">{label}</span>', unsafe_allow_html=True)
        st.metric("Survival Probability", f"{prob:.1%}")
    with r2:
        st.metric("Model Used", result["model_used"])
        st.metric("Death Probability", f"{result['death_probability']:.1%}")
    with r3:
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob * 100,
            title={"text": "Survival Probability (%)"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#166534" if survived else "#991b1b"},
                "steps": [
                    {"range": [0, 40], "color": "#fee2e2"},
                    {"range": [40, 70], "color": "#fef9c3"},
                    {"range": [70, 100], "color": "#dcfce7"},
                ],
            },
        ))
        fig.update_layout(height=250, margin=dict(l=20, r=20, t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)

    if show_explanation and "top_contributions" in result:
        st.subheader("🔍 Why this prediction? (SHAP explanation)")
        contrib_df = pd.DataFrame(result["top_contributions"])
        contrib_df["direction"] = contrib_df["shap_value"].apply(
            lambda v: "Pushes toward survival" if v > 0 else "Pushes toward risk"
        )
        fig2 = go.Figure(go.Bar(
            x=contrib_df["shap_value"],
            y=contrib_df["feature"],
            orientation="h",
            marker_color=["#166534" if v > 0 else "#991b1b" for v in contrib_df["shap_value"]],
        ))
        fig2.update_layout(
            title="Top Feature Contributions (SHAP values)",
            xaxis_title="SHAP value (impact on survival prediction)",
            height=400, margin=dict(l=10, r=10, t=40, b=10),
        )
        st.plotly_chart(fig2, use_container_width=True)
        st.caption(
            "Positive SHAP values push the prediction toward **survival**; "
            "negative values push toward **higher risk**. Base value: "
            f"{result.get('base_value', 0):.3f}"
        )

st.divider()
st.caption(
    "⚠️ Disclaimer: This system is built on synthetic/demonstration data for "
    "educational and portfolio purposes. It must not be used for real clinical "
    "decision-making."
)