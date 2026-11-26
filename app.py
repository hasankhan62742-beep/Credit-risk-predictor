import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import json

st.set_page_config(page_title="Credit Risk Intelligence System", page_icon="💳", layout="wide")

@st.cache_resource
def load_artifacts():
    model = joblib.load("credit_risk_model.pkl")
    feature_names = joblib.load("feature_names.pkl")
    # NOTE: shap_explainer.pkl is not loaded on purpose - it was pickled with numba
    # inside it (Python 3.12 training env) and Streamlit Cloud cannot unpickle it.
    # Building the explainer fresh from the model gives the same SHAP output.
    explainer = shap.TreeExplainer(model)
    with open("model_config.json") as f:
        config = json.load(f)
    return model, feature_names, explainer, config

model, feature_names, explainer, config = load_artifacts()

def probability_to_credit_score(prob_bad, min_score=300, max_score=850):
    return round(max_score - (prob_bad * (max_score - min_score)))

def risk_tier(score):
    if score >= 740:
        return "Excellent", "🟢"
    elif score >= 670:
        return "Good", "🟢"
    elif score >= 580:
        return "Fair", "🟡"
    else:
        return "Poor", "🔴"

st.title("💳 Credit Risk Intelligence System")
st.markdown(
    "AI-powered credit scoring engine using **XGBoost** with **SHAP explainability**. "
    "Trained on 150,000 real US consumer credit records."
)
st.divider()

st.sidebar.header("📋 Applicant Financial Profile")

age = st.sidebar.number_input("Age", min_value=18, max_value=100, value=35)
monthly_income = st.sidebar.number_input("Monthly Income ($)", min_value=0, value=5000, step=100)
dependents = st.sidebar.number_input("Number of Dependents", min_value=0, max_value=15, value=0)
utilization = st.sidebar.slider("Revolving Credit Utilization (0-1+)", 0.0, 2.0, 0.3, 0.01)
debt_ratio = st.sidebar.number_input("Debt Ratio (Debt/Income)", min_value=0.0, value=0.3, step=0.01)
open_credit_lines = st.sidebar.number_input("Open Credit Lines & Loans", min_value=0, value=5)
real_estate_loans = st.sidebar.number_input("Real Estate Loans/Lines", min_value=0, value=1)
late_30_59 = st.sidebar.number_input("Times 30-59 Days Late (past 2 yrs)", min_value=0, max_value=20, value=0)
late_60_89 = st.sidebar.number_input("Times 60-89 Days Late (past 2 yrs)", min_value=0, max_value=20, value=0)
late_90 = st.sidebar.number_input("Times 90+ Days Late (past 2 yrs)", min_value=0, max_value=20, value=0)

predict_btn = st.sidebar.button("🔍 Calculate Credit Score", use_container_width=True, type="primary")

if predict_btn:
    total_late = late_30_59 + late_60_89 + late_90
    has_been_late = int(total_late > 0)
    income_per_dependent = monthly_income / (dependents + 1)
    credit_lines_per_age = open_credit_lines / age
    debt_to_income_flag = int(debt_ratio > 1)
    if utilization <= 0.3:
        util_band = 0
    elif utilization <= 0.6:
        util_band = 1
    elif utilization <= 1.0:
        util_band = 2
    else:
        util_band = 3

    input_dict = {
        "RevolvingUtilizationOfUnsecuredLines": utilization,
        "age": age,
        "NumberOfTime30-59DaysPastDueNotWorse": late_30_59,
        "DebtRatio": debt_ratio,
        "MonthlyIncome": monthly_income,
        "NumberOfOpenCreditLinesAndLoans": open_credit_lines,
        "NumberOfTimes90DaysLate": late_90,
        "NumberRealEstateLoansOrLines": real_estate_loans,
        "NumberOfTime60-89DaysPastDueNotWorse": late_60_89,
        "NumberOfDependents": dependents,
        "DebtToIncomeFlag": debt_to_income_flag,
        "TotalLatePayments": total_late,
        "HasBeenLate": has_been_late,
        "IncomePerDependent": income_per_dependent,
        "CreditLinesPerAge": credit_lines_per_age,
        "UtilizationBand": util_band,
    }

    input_df = pd.DataFrame([input_dict])[feature_names]

    prob_default = model.predict_proba(input_df)[0][1]
    score = probability_to_credit_score(prob_default)
    tier, emoji = risk_tier(score)
    decision = "✅ APPROVE" if score >= 580 else "❌ REJECT"

    col1, col2 = st.columns([1, 1.5])

    with col1:
        st.subheader("Credit Decision")
        st.metric("Credit Score", score, help="FICO-style score, 300-850 range")
        st.write(f"**Risk Tier:** {emoji} {tier}")
        st.write(f"**Probability of Default:** {prob_default*100:.1f}%")

        if decision.startswith("✅"):
            st.success(decision)
        else:
            st.error(decision)

        st.info("ℹ️ This is an AI decision-support tool. Final lending decisions should always involve human underwriter review and comply with fair lending regulations.")

    with col2:
        st.subheader("Why this score? (SHAP Explanation)")
        shap_values = explainer.shap_values(input_df)

        fig, ax = plt.subplots(figsize=(8, 6))
        shap.plots.waterfall(
            shap.Explanation(
                values=shap_values[0],
                base_values=explainer.expected_value,
                data=input_df.iloc[0],
                feature_names=feature_names
            ),
            show=False
        )
        st.pyplot(fig)

st.divider()
st.caption("Built with XGBoost + SHAP + Streamlit | Trained on 150K US Consumer Credit Records | Qadeer Automations")
