import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Hand Gender Prediction",
    page_icon="✋",
    layout="centered"
)

# Load model
model = joblib.load("final_gender_model.pkl")

# Final selected features
final_features = [
    "D40", "D73", "D74", "D37", "D45", "D53", "D86",
    "D44", "D82", "D35", "D27", "D11", "D49", "D16"
]

st.title("✋ Hand Dimension Gender Prediction")
st.write("ทำนายเพศจากมิติมือ 14 มิติ")
st.info("Gender coding: 0 = Male, 1 = Female")

with st.form("gender_prediction_form"):
    st.subheader("กรอกค่ามิติมือ")

    input_data = {}

    col1, col2 = st.columns(2)

    for i, feature in enumerate(final_features):
        with col1 if i % 2 == 0 else col2:
            input_data[feature] = st.number_input(
                label=feature,
                min_value=0.0,
                max_value=300.0,
                value=0.0,
                step=0.01,
                format="%.2f"
            )

    submit = st.form_submit_button("Predict")

if submit:
    X_new = pd.DataFrame([input_data], columns=final_features)

    prediction = model.predict(X_new)[0]
    probability = model.predict_proba(X_new)[0]

    st.subheader("ผลการทำนาย")

    if prediction == 0:
        st.success("ผลทำนาย: Male")
    else:
        st.success("ผลทำนาย: Female")

    st.write(f"Probability Male: {probability[0]:.4f}")
    st.write(f"Probability Female: {probability[1]:.4f}")

    st.subheader("ข้อมูลที่กรอก")
    st.dataframe(X_new)