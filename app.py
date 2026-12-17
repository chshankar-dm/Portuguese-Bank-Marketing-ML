
import streamlit as st
import pandas as pd
import joblib
import json
from pathlib import Path

# Import is required to deserialize the custom pipeline
from bank_features import BankFeatureEngineer

st.set_page_config(
    page_title="Bank Marketing Prediction",
    page_icon="🏦",
    layout="wide"
)

MODEL = Path("model/bank_term_deposit_model.joblib")
META = Path("model/model_metadata.json")

@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL)
    with open(META, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return model, metadata

st.title("🏦 Portuguese Bank Marketing Prediction")
st.write(
    "Machine Learning application to estimate customer "
    "subscription likelihood for a bank term deposit."
)

if not MODEL.exists() or not META.exists():
    st.error("Model files are missing. Check the model folder.")
    st.stop()

try:
    model, metadata = load_artifacts()
except Exception as e:
    st.error(f"Could not load model: {e}")
    st.stop()

threshold = metadata["decision_threshold"]

st.info("Enter the customer's information. Only pre-call features are used.")

with st.form("prediction_form"):
    st.subheader("Customer details")

    c1, c2, c3 = st.columns(3)

    with c1:
        age = st.number_input("Age", 18, 100, 35)
        job = st.selectbox("Job", [
            "admin.", "blue-collar", "entrepreneur", "housemaid",
            "management", "retired", "self-employed", "services",
            "student", "technician", "unemployed", "unknown"
        ])
        marital = st.selectbox("Marital status", [
            "married", "single", "divorced", "unknown"
        ])
        education = st.selectbox("Education", [
            "university.degree", "high.school", "basic.9y",
            "professional.course", "basic.6y", "basic.4y",
            "illiterate", "unknown"
        ])

    with c2:
        default = st.selectbox("Credit default", ["no", "yes", "unknown"])
        housing = st.selectbox("Housing loan", ["yes", "no", "unknown"])
        loan = st.selectbox("Personal loan", ["no", "yes", "unknown"])
        contact = st.selectbox("Contact type", ["cellular", "telephone"])

    with c3:
        month = st.selectbox("Contact month", [
            "mar", "apr", "may", "jun", "jul",
            "aug", "sep", "oct", "nov", "dec"
        ])
        day_of_week = st.selectbox("Day of week", [
            "mon", "tue", "wed", "thu", "fri"
        ])
        campaign = st.number_input("Campaign contacts", 1, 100, 1)
        pdays = st.number_input(
            "Days since previous contact (999 = never)",
            0, 999, 999
        )

    st.subheader("Previous campaign and economic details")

    c4, c5 = st.columns(2)

    with c4:
        previous = st.number_input("Previous contacts", 0, 100, 0)
        poutcome = st.selectbox(
            "Previous campaign outcome",
            ["nonexistent", "failure", "success"]
        )
        emp_var_rate = st.number_input(
            "Employment variation rate", value=1.1
        )
        cons_price_idx = st.number_input(
            "Consumer price index", value=93.994
        )

    with c5:
        cons_conf_idx = st.number_input(
            "Consumer confidence index", value=-36.4
        )
        euribor3m = st.number_input("Euribor 3 month rate", value=4.857)
        nr_employed = st.number_input("Number of employees", value=5191.0)

    submit = st.form_submit_button("Predict Subscription")

if submit:
    customer = pd.DataFrame([{
        "age": age,
        "job": job,
        "marital": marital,
        "education": education,
        "default": default,
        "housing": housing,
        "loan": loan,
        "contact": contact,
        "month": month,
        "day_of_week": day_of_week,
        "campaign": campaign,
        "pdays": pdays,
        "previous": previous,
        "poutcome": poutcome,
        "emp.var.rate": emp_var_rate,
        "cons.price.idx": cons_price_idx,
        "cons.conf.idx": cons_conf_idx,
        "euribor3m": euribor3m,
        "nr.employed": nr_employed
    }])

    try:
        # Enforce the exact original notebook feature order
        customer = customer[metadata["input_features"]]

        probability = model.predict_proba(customer)[0, 1]
        prediction = int(probability >= threshold)

        st.divider()
        st.subheader("Prediction results")

        st.metric(
            "Estimated subscription score",
            f"{probability * 100:.2f}%"
        )
        st.progress(float(probability))

        if prediction == 1:
            st.success("Prediction: Likely to subscribe")
        else:
            st.warning("Prediction: Not likely to subscribe")

        if probability >= threshold:
            st.write("Contact priority: High")
        elif probability >= threshold / 2:
            st.write("Contact priority: Medium")
        else:
            st.write("Contact priority: Low")

        st.caption(
            f"Decision threshold: {threshold:.4f} | "
            "Predictions are estimates, not guarantees."
        )

    except Exception as e:
        st.error(f"Prediction error: {e}")

st.divider()
st.caption("PRCP-1000 | Portuguese Bank Marketing ML Project")
