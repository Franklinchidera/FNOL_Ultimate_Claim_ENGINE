import pandas as pd
import numpy as np
import streamlit as st
from overview import customer_overview
from visualization import visualize
from prediction import FNOL_Prediction
from Retrain_DB import show_retraining_UI
from models import load_model
import os 

# -----------------------------------
# Data loading functions
# -----------------------------------

CLAIMS_PATH = "claims_table.csv"
POLICYHOLDER_PATH = "policyholder_table.csv"


@st.cache_data
def load_raw_data():
    claims_df = pd.read_csv(CLAIMS_PATH)
    policyholder_df = pd.read_csv(POLICYHOLDER_PATH)
    return claims_df, policyholder_df


@st.cache_data
def build_claims_data(claims_df, policyholder_df):
    claims_data = claims_df.merge(
        policyholder_df,
        on="Customer_ID",   # confirm this key exists in BOTH tables
        how="left"
    )
    return claims_data


# -----------------------------------
# Main app
# -----------------------------------

def main():
    st.sidebar.title("FNOL - Insurance Claim Prediction App")

    app_mode = st.sidebar.selectbox(
        "Choose the App Mode",
        [
            "Customer Overview",
            "Data Visualization",
            "FNOL Prediction",
            "Retrain Model"
        ]
    )

    # Load and build data
    claims_df, policyholder_df = load_raw_data()
    claims_data = build_claims_data(claims_df, policyholder_df)
    st.write("Claims data columns:", claims_data.columns.tolist())


    # App routing
    if app_mode == "Customer Overview":
        customer_overview(claims_data)

    elif app_mode == "Data Visualization":
        visualize(claims_data)

    elif app_mode == "FNOL Prediction":
        FNOL_Prediction(claims_data)

    elif app_mode == "Retrain Model":
        show_retraining_UI()


if __name__ == "__main__":
    main()
