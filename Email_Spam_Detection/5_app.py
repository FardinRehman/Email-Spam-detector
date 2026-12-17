import streamlit as st
from predict import predict_email

st.title("📩 Spam Email Detector")

input_text = st.text_area("Enter email text")

if st.button("Check"):
    result = predict_email(input_text)
    st.success(result)