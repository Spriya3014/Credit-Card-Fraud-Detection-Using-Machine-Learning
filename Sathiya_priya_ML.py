import streamlit as st
import pandas as pd
import pickle

# Load the model and feature names
with open("fraud_pipeline.pkl", "rb") as file:
    saved_obj = pickle.load(file)
    model = saved_obj['model']
    feature_names = saved_obj['features']

st.title("💳 Credit Card Fraud Detection App")

uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)

    st.write("### Uploaded Data:")
    st.dataframe(data.head())

    # Ensure data has the same columns in the same order
    # Drop unwanted columns and reorder
    data = data.reindex(columns=feature_names, fill_value=0)

    # Make predictions
    predictions = model.predict(data)
    data['Prediction'] = predictions
    data['Prediction'] = data['Prediction'].map({0: 'Legit', 1: 'Fraud'})

    st.write("### Predictions:")
    st.dataframe(data)

    # Download option
    csv = data.to_csv(index=False).encode('utf-8') #UTF-8 stands for "Unicode Transformation Format – 8-bit".
    # It’s a character encoding — a system that tells your computer how to represent text (letters, numbers, symbols, emojis, etc.) as binary data (0s and 1s)
    st.download_button(
        label="📥 Download Predictions",
        data=csv,
        file_name="fraud_predictions.csv",
        mime="text/csv"
    )