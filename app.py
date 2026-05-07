import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import shap
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(page_title="FraudGuard AI", layout="wide")

# =========================
# HEADER (FINTECH STYLE)
# =========================
st.markdown("""
# 🏦 FraudGuard AI
### Real-Time Financial Fraud Detection System
---
""")

# =========================
# UI THEME
# =========================
st.markdown("""
<style>
.stApp {
    background-color: #0B0F19;
    color: white;
}
h1, h2, h3 {
    color: #00E5FF;
}
</style>
""", unsafe_allow_html=True)

# =========================
# LOGIN SYSTEM
# =========================
st.sidebar.title("🔐 Secure Login")

user = st.sidebar.text_input("Username")
pwd = st.sidebar.text_input("Password", type="password")

if user != "admin" or pwd != "admin123":
    st.warning("Please login to access FraudGuard AI system")
    st.stop()

# =========================
# LOAD MODEL + DATA
# =========================
model = joblib.load("model.pkl")
df = pd.read_csv("data.csv")

X = df.drop("Class", axis=1)
y = df["Class"]

# =========================
# NAVIGATION
# =========================
menu = st.sidebar.selectbox(
    "Navigation",
    ["Dashboard", "Predict Fraud", "Model Analytics"]
)

# =========================
# DASHBOARD
# =========================
if menu == "Dashboard":

    st.title("💳 FraudGuard AI Dashboard")

    st.markdown("### 📊 Overview of Financial Transactions")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Fraud Distribution")
        fig, ax = plt.subplots()
        df["Class"].value_counts().plot(kind="bar", ax=ax)
        st.pyplot(fig)

    with col2:
        st.subheader("Transaction Amount Distribution")
        fig, ax = plt.subplots()
        ax.hist(df["Amount"], bins=40)
        st.pyplot(fig)

    st.download_button(
        "📥 Download Dataset",
        df.to_csv(index=False),
        "fraud_data.csv"
    )

    st.info("Fraud detection systems must balance precision and false positives in real-time environments.")

# =========================
# PREDICTION PAGE
# =========================
elif menu == "Predict Fraud":

    st.title("🔍 Real-Time Fraud Detection Engine")

    col1, col2 = st.columns(2)

    with col1:
        amount = st.number_input("Transaction Amount", 0.0, 10000.0, 100.0)

    with col2:
        time = st.number_input("Transaction Time", 0.0, 200000.0, 50000.0)

    input_data = np.array([time] + [0]*(X.shape[1]-2) + [amount])

    if st.button("Analyze Transaction"):

        prob = model.predict_proba([input_data])[0][1]
        pred = model.predict([input_data])[0]

        st.write("### Fraud Probability:", f"{prob:.2%}")

        # Risk levels
        if prob > 0.7:
            st.error("🚨 HIGH RISK FRAUD DETECTED")
        elif prob > 0.3:
            st.warning("⚠ MEDIUM RISK TRANSACTION")
        else:
            st.success("✅ LOW RISK TRANSACTION")

        # =========================
        # RISK GAUGE
        # =========================
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob * 100,
            title={'text': "Fraud Risk Meter"},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': "red"},
                'steps': [
                    {'range': [0, 30], 'color': "green"},
                    {'range': [30, 70], 'color': "orange"},
                    {'range': [70, 100], 'color': "red"}
                ]
            }
        ))

        st.plotly_chart(fig)

# =========================
# MODEL ANALYTICS
# =========================
elif menu == "Model Analytics":

    st.title("🧠 AI Model Performance & Explainability")

    y_pred = model.predict(X)
    acc = model.score(X, y)

    # =========================
    # METRICS
    # =========================
    st.subheader("📊 Model Performance Summary")

    col1, col2, col3 = st.columns(3)
    col1.metric("Model Type", "Random Forest")
    col2.metric("Accuracy", f"{acc:.2%}")
    col3.metric("Features", str(X.shape[1]))

    # =========================
    # CONFUSION MATRIX
    # =========================
    st.subheader("Confusion Matrix")

    cm = confusion_matrix(y, y_pred)

    fig, ax = plt.subplots()
    ConfusionMatrixDisplay(cm).plot(ax=ax)
    st.pyplot(fig)

    # =========================
    # SHAP EXPLAINABILITY (FIXED)
    # =========================
    st.subheader("Feature Explainability (SHAP)")

    sample = X.sample(1)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sample)

    if isinstance(shap_values, list):
        values = shap_values[1]
    else:
        values = shap_values

    fig = plt.figure()
    shap.summary_plot(values, sample, plot_type="bar", show=False)

    st.pyplot(fig)