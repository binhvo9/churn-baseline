# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path

st.set_page_config(page_title="📉 Churn Predictor", layout="centered")
st.title("📉 Customer Churn Prediction App")

# --- Load model ---
MODEL_PATH = Path("models/logreg_churn.pkl")
METRICS_PATH = Path("reports/metrics.json")

if not MODEL_PATH.exists():
    st.error("❌ Không tìm thấy models/logreg_churn.pkl. Hãy chạy: `python src/train_model.py` trước.")
    st.stop()

if not METRICS_PATH.exists():
    st.error("❌ Không tìm thấy reports/metrics.json. Hãy chạy: `python src/train_model.py` trước.")
    st.stop()

model = joblib.load(MODEL_PATH)

with open(METRICS_PATH) as f:
    metrics = json.load(f)

# Lấy threshold tốt nhất theo F1 (đã tính khi train)
threshold = metrics.get("best_threshold_by_f1", {}).get("threshold", 0.5)

numeric_cols = metrics.get("numeric_cols", [])
categorical_cols = metrics.get("categorical_cols", [])

st.write("Nhập thông tin khách hàng → dự đoán nguy cơ churn (rời bỏ).")
st.write(f"(Logistic Regression pipeline • best F1 threshold = **{threshold}**)")

# --- Form inputs ---
with st.form("churn_form"):
    st.subheader("🧾 Thông tin khách hàng")

    # Chia cột cho gọn
    n_cols = 3
    cols = st.columns(n_cols)

    user_vals = {}

    # Numeric fields
    for i, feat in enumerate(numeric_cols):
        with cols[i % n_cols]:
            user_vals[feat] = st.number_input(feat, value=0.0)

    # Categorical fields
    for i, feat in enumerate(categorical_cols):
        with cols[i % n_cols]:
            # Không biết category set cụ thể lúc train, nên cho text input/option Yes/No phổ biến
            # Nếu dataset của bạn chủ yếu Yes/No, bạn có thể dùng:
            # user_vals[feat] = st.selectbox(feat, ["No", "Yes"])
            user_vals[feat] = st.text_input(feat, value="No")

    submitted = st.form_submit_button("🔮 Predict")

if submitted:
    # Tạo DataFrame 1 hàng với đúng tên cột như lúc train
    X_input = pd.DataFrame([user_vals], columns=numeric_cols + categorical_cols)

    # Predict
    try:
        proba = float(model.predict_proba(X_input)[:, 1][0])
        pred = int(proba >= threshold)

        st.markdown(f"**Risk probability:** {proba:.2%}")
        if pred == 1:
            st.warning("**Prediction:** 1 → Khả năng churn CAO")
        else:
            st.success("**Prediction:** 0 → Khả năng churn THẤP")
    except Exception as e:
        st.error(f"❌ Không dự đoán được. Kiểm tra lại input/kiểu dữ liệu.\n\nError: {e}")
        st.info("Gợi ý: Điền đúng định dạng như lúc train (ví dụ Yes/No, nam/nữ, v.v.). OneHotEncoder có handle_unknown='ignore' nên vẫn ổn nếu có giá trị lạ, nhưng tốt nhất nên đồng nhất.")
