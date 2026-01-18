import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import streamlit as st

def visualize(claims_data):
    st.title("Claims Data Visualization")
    st.markdown(" ### Explore various visualizations of the Insurance Claims Data")

    viz_type = st.selectbox("Select Visualization Type", 
                 ["Distribution of Ultimate Claim Amount", "Claims by Type", "Driver Age Distribution", 
                  "Estimated vs Ultimate Claim Amount", "Vehicle Year Distribution", "Claims by Weather Conditions"])
    
    if viz_type == "Distribution of Ultimate Claim Amount":
        st.subheader("Distribution of Ultimate Claim Amount")
        fig, ax = plt.subplots()
        sns.histplot(claims_data['Ultimate_Claim_Amount'], bins=30, kde=True, ax=ax)
        ax.set_xlabel("Ultimate Claim Amount")
        ax.set_ylabel("Frequency")
        st.pyplot(fig) 
    elif viz_type == "Claims by Type":
        st.subheader("Number of Claims by Type")
        fig, ax = plt.subplots()
        sns.countplot(data=claims_data, y='Claim_Type', order=claims_data['Claim_Type'].value_counts().index, ax=ax)
        ax.set_xlabel("Claims Type")
        ax.set_ylabel("Number of Claims")
        st.pyplot(fig)
    elif viz_type == "Driver Age Distribution":
        st.subheader("Driver Age Distribution")
        fig, ax = plt.subplots()
        sns.histplot(claims_data['Driver_Age'], bins=30, kde=True, ax=ax)
        ax.set_xlabel("Driver Age")
        ax.set_ylabel("Frequency")
        st.pyplot(fig)
    elif viz_type == "Estimated vs Ultimate Claim Amount":
        st.subheader("Estimated vs Ultimate Claim Amount")
        fig, ax = plt.subplots()
        sns.scatterplot(data=claims_data, x='Estimated_Claim_Amount', y='Ultimate_Claim_Amount', ax=ax)
        ax.set_xlabel("Estimated Claim Amount")
        ax.set_ylabel("Ultimate Claim Amount")
        st.pyplot(fig)
    elif viz_type == "Vehicle Year Distribution":
        st.subheader("Vehicle Year Distribution")
        fig, ax = plt.subplots()
        sns.histplot(claims_data['Vehicle_Year'], bins=30, kde=True, ax=ax)
        ax.set_xlabel("Vehicle Year")
        ax.set_ylabel("Frequency")
        st.pyplot(fig)
    elif viz_type == "Claims by Weather Conditions":
        st.subheader("Number of Claims by Weather Conditions")
        fig, ax = plt.subplots()
        sns.countplot(data=claims_data, x='Weather_Condition', order=claims_data['Weather_Condition'].value_counts().index, ax=ax)
        ax.set_xlabel("Weather Conditions")
        ax.set_ylabel("Number of Claims")
        st.pyplot(fig)

    st.markdown("---") 
    st.markdown("### Note: Use the dropdown above to select different visualizations.") 

    