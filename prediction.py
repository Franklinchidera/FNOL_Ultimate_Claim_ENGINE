import streamlit as st
import pandas as pd
import numpy as np
from models import load_model 

def FNOL_Prediction(claims_data): 
    st.title("First Notice of Loss (FNOL) - Claim Amount Prediction")
    st.markdown(" ### Predicting Ultimate Claim Amount Based on Incident Details") 

    #Layout for input fields

    col1, col2  = st.columns([2,1])

    with col1:
        st.subheader("Enter Claim Details")

        with st.form("Prediction_Form"): 
            col1a, col1b = st.columns(2)

            with col1a:
                claim_type = st.selectbox(
                    "Claims Type", 
                    options=claims_data['Claim_Type'].unique()
                )
                estimated_claim_amount = st.number_input(
                    "Estimated Claim Amount", 
                    min_value= 0, 
                    value= 1000,
                    step= 100
                )
                Traffic_Condition = st.selectbox(
                    "Traffic Condition", 
                    options=claims_data['Traffic_Condition'].unique()
                )
                Weather_Condition = st.selectbox(
                    "Weather Condition", 
                    options = claims_data['Weather_Condition'].unique()
                )
            with col1b:
                Vehicle_Type = st.selectbox(
                    "Vehicle Type", 
                    options=claims_data['Vehicle_Type'].unique()
                )
                Vehicle_Year = st.number_input(
                    "Vehicle Year", 
                    min_value= 1980, 
                    max_value= 2100, 
                    value= 2010
                )
                Driver_Age = st.number_input( 
                    "Driver Age", 
                    min_value= 16, 
                    max_value= 100, 
                    value= 30
                )
                License_Duration = st.number_input( 
                    "License Duration (Years)", 
                    min_value= 0, 
                    max_value= 80, 
                    value= 10
                )

            predict_button = st.form_submit_button("Predict Ultimate Claim Amount", use_container_width=True) 


    with col2: 
        st.subheader("Input Summary")
        st.info(f""" Selected Parameters:
                - Claims Type: {claim_type}
                - Estimated Claim Amount: {estimated_claim_amount:,.2f}
                - Traffic Condition: {Traffic_Condition}
                - Weather Condition: {Weather_Condition}
                - Vehicle Type: {Vehicle_Type}
                - Vehicle Year: {Vehicle_Year}
                - Driver Age: {Driver_Age}
                - License Duration (Years): {License_Duration}""" ) 
        
    if predict_button:
        st.markdown("---")
        st.subheader("Prediction Result")   

        try: 
            #Load Model + Feature Columns 
            model, feature_columns = load_model()

            input_data = pd.DataFrame({
                "Claim_Type": [str(claim_type)],
                "Estimated_Claim_Amount": [(estimated_claim_amount)],
                "Traffic_Conditions": [str(Traffic_Condition)],
                "Weather_Conditions": [str(Weather_Condition)],
                "Vehicle_Type": [str(Vehicle_Type)],
                "Vehicle_Year": [(Vehicle_Year)],
                "Driver_Age": [(Driver_Age)],
                "License_Duration": [(License_Duration)]
            })
            #One-Hot Encoding for Categorical Variables
            input_encoded = pd.get_dummies(input_data, drop_first=True, dtype=int)

            #Align input data with training feature columns
            input_encoded = input_encoded.reindex(
                columns=feature_columns, 
                fill_value=0
            )

            with st.spinner("Generating Prediction..."):
                prediction = model.predict(input_encoded)
                predicted_amount = np.expm1(prediction[0]) #Inverse of log1p transformation

            col_result1, col_result2, col_result3 = st.columns(3)

            with col_result1: 
                st.metric(
                    "Estimated Claim Amount", 
                    f"£{estimated_claim_amount:,.2f}"
                )
            with col_result2:
                st.metric(
                    "Predicted Ultimate Claim Amount", 
                    f"£{predicted_amount:,.2f}"
                    f"£{predicted_amount - estimated_claim_amount:,.2f}" 
                )

            with col_result3:
                variance = ((predicted_amount - estimated_claim_amount)/estimated_claim_amount) * 100
                st.metric(
                    "Variance",
                    f"{variance:+.2f}%"
                )
            st.success("Prediction Generated Successfully!")

            if predicted_amount > estimated_claim_amount: 
                st.warning("Note: The predicted ultimate claim amount exceeds the estimated claim amount. Further review may be necessary.")

            else: 
                st.info("The predicted ultimate claim amount is within the estimated range.")


        except Exception as e:
            st.error(f"Error making the prediction: {e}")
            st.info("Please ensure all the model and feature files are correctly set up.")

    st.markdown("---")



  