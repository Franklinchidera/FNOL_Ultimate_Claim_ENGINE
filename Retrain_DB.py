
import streamlit as st
import pandas as pd
from models import retrain_model

def show_retraining_UI():
    st.title("Retrain the Model with New Data")

    uploaded_file = st.file_uploader("Upload New Training Data (CSV)", type=["csv"])
    if uploaded_file is not None:
        new_data = pd.read_csv(uploaded_file)
        st.write("New Data Preview:")
        st.dataframe(new_data.head())

        if st.button("Retrain Model"):
            with st.spinner("Retraining the model..."):
                results = retrain_model(new_data)
            st.success("Model retrained successfully!")

            st.write(f"Old MSE: {results['rmse_old']:.2f}")
            st.write(f"New MSE: {results['rmse_new']:.2f}")

            if results['promoted']:
                st.balloons()
                st.success("New model promoted to production!")
            else:
                st.info("New model did not outperform the production model.")

