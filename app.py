import streamlit as st
import pandas as pd
import joblib

st.title("Customer Churn Prediction")
model=joblib.load("model.pkl")
st.write("Upload or adapt this UI to your dataset columns.")
st.info("This template expects the trained model and matching input columns.")
