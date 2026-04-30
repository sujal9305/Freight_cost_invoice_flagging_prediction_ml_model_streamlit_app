import streamlit as st
import pandas as pd
import joblib

# =========================
# LOAD MODELS
# =========================
invoice_model = joblib.load("invoice_flagging/models/invoice_flagging_model.pkl")
invoice_scaler = joblib.load("invoice_flagging/models/scaler.pkl")

freight_model = joblib.load("Freight_cost_prediction/models/predict_freight_model.pkl")

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="ML Prediction Dashboard",
    layout="wide"
)

# =========================
# CUSTOM CSS (UI Styling)
# =========================
st.markdown("""
    <style>
    .invoice-box {
        background-color: #e3f2fd;
        padding: 20px;
        border-radius: 10px;
    }
    .freight-box {
        background-color: #e8f5e9;
        padding: 20px;
        border-radius: 10px;
    }
    </style>
""", unsafe_allow_html=True)

# =========================
# TITLE
# =========================
st.title("📊 ML Prediction Dashboard")

tab1, tab2 = st.tabs(["🔵 Invoice Flagging", "🟢 Freight Prediction"])

# =========================
# 🔵 INVOICE FLAGGING
# =========================
with tab1:
    st.markdown('<div class="invoice-box">', unsafe_allow_html=True)
    st.header("Invoice Flag Prediction")

    st.subheader("Enter Invoice Details")

    col1, col2 = st.columns(2)

    with col1:
        invoice_quantity = st.number_input("Invoice Quantity", value=10)
        invoice_dollars = st.number_input("Invoice Dollars", value=10000)

    with col2:
        freight = st.number_input("Freight", value=200)
        total_item_quantity = st.number_input("Total Item Quantity", value=10)
        total_item_dollars = st.number_input("Total Item Dollars", value=9800)

    if st.button("Predict Invoice Flag"):
        input_data = pd.DataFrame({
            "invoice_quantity": [invoice_quantity],
            "invoice_dollars": [invoice_dollars],
            "Freight": [freight],
            "total_item_quantity": [total_item_quantity],
            "total_item_dollars": [total_item_dollars]
        })

        # scale
        input_scaled = invoice_scaler.transform(input_data)

        prediction = invoice_model.predict(input_scaled)[0]

        if prediction == 1:
            st.error("🚩 This invoice is FLAGGED")
        else:
            st.success("✅ This invoice is SAFE")

    st.subheader("Example Input (Safe Case)")
    st.code("""
invoice_quantity = 10
invoice_dollars = 10000
Freight = 200
total_item_quantity = 10
total_item_dollars = 9800
    """)

    st.markdown('</div>', unsafe_allow_html=True)

# =========================
# 🟢 FREIGHT PREDICTION
# =========================
with tab2:
    st.markdown('<div class="freight-box">', unsafe_allow_html=True)
    st.header("Freight Cost Prediction")

    st.subheader("Enter Order Details")

    dollars = st.number_input("Total Dollars", value=10000)

    if st.button("Predict Freight Cost"):
        input_data = pd.DataFrame({
            "Dollars": [dollars]
        })

        prediction = freight_model.predict(input_data)[0]

        st.success(f"💰 Predicted Freight Cost: ₹ {round(prediction,2)}")

    st.subheader("Example Input")
    st.code("""
Dollars = 10000
    """)

    st.markdown('</div>', unsafe_allow_html=True)