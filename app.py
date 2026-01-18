import pandas as pd
import numpy as np
import streamlit as st
from overview import customer_overview
from visualization import visualize
from prediction import FNOL_Prediction
from Retrain_DB import show_retraining_UI
from models import load_model
import os 


def main(): 
        st.sidebar.title("FNOL - Insurance Claim Prediction App")
        app_mode = st.sidebar.selectbox("Choose the App Mode", 
                                        ["Customer Overview", "Data Visualization", "FNOL Prediction", "Retrain Model"])

    #Load Claims Data 
        claims_data = pd.read_csv("C:/Users/Testing/OneDrive - hull.ac.uk/Documents/AMDARI/2nd_Project FNOL/FNOL/FNOL1/claims_policy_merged_cleaned.csv")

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
    


