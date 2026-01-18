import streamlit as st 
import pandas as pd

def customer_overview(claims_data): 
    st.title("Customer Claims Overview Dashboard")
    st.markdown(" ### Comprehensive overview of Insurance Claims Data") 


# -----Top KPI's ----- 
    st.subheader("Key Performance Indicators") 
    
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        min_claim = claims_data['Ultimate_Claim_Amount'].min()
        st.metric("Minimum Claim Amount", f"£{min_claim:,.2f}") 

    with col2:
        max_claim = claims_data['Ultimate_Claim_Amount'].max()
        st.metric("Maximum Claim Amount", f"£{max_claim:,.2f}")

    with col3: 
        youngest_driver = claims_data['Driver_Age'].min()
        st.metric("Youngest Driver Age", f"{youngest_driver} years")

    with col4:
        oldest_driver = claims_data['Driver_Age'].max()
        st.metric("Oldest Driver Age", f"{oldest_driver} years")

    st.markdown("---")


    # ------ Claims Type Analysis ----- 
    st.subheader("Claims Type Analysis") 
    claims_type_analysis = claims_data.groupby('Claim_Type').agg({
        'Estimated_Claim_Amount': ['sum', 'mean', 'count'],
        'Ultimate_Claim_Amount': ['sum', 'mean']
    }).round(2)

    claims_type_analysis.columns = ['Est_Total', 'Est_Avg', 'Num_Claims', 'Ult_Total', 'Ult_Avg']
    claims_type_analysis = claims_type_analysis.reset_index()

    #Display into two columns 
    col1, col2 = st.columns(2) 

    with col1: 
        st.markdown("#### Claim Type Summary")
        st.dataframe(claims_type_analysis, use_container_width=True, hide_index=True)

    with col2: 
        st.markdown("#### Key Insights")

        highest_claim_type = claims_type_analysis.loc[claims_type_analysis['Ult_Total'].idxmax()]
        lowest_claim_type = claims_type_analysis.loc[claims_type_analysis['Ult_Total'].idxmin()]

        st.info(f"### Highest Cost Type: {highest_claim_type['Claim_Type']} (£{highest_claim_type['Ult_Total']:,.2f})")
        st.warning(f"### Lowest Cost Type: {lowest_claim_type['Claim_Type']} (£{lowest_claim_type['Ult_Total']:,.2f})")

        total_claims = claims_type_analysis['Num_Claims'].sum()
        st.success(f'## Total Number of Claims: {total_claims}')

        st.markdown("---")

    # ------ Traffic and Weather Conditions Analysis -----
    st.subheader("Traffic and Weather Conditions Analysis") 

    col1, col2 = st.columns(2) 

    with col1: 
        st.markdown("Traffic Conditions Summary")
        traffic_count = claims_data['Traffic_Condition'].value_counts()
        st.dataframe(
            traffic_count.reset_index().rename(
            columns = {'index': 'Traffic_Condition', 'Traffic_Condition': 'Count'}), 
            use_container_width=True, hide_index=True)
        
    with col2: 
        st.markdown("Weather Conditions Summary")
        weather_count = claims_data['Weather_Condition'].value_counts()
        st.dataframe(
            weather_count.reset_index().rename(
            columns = {'index': 'Weather_Condition', 'Weather_Condition': 'Count'}), 
            use_container_width=True, hide_index=True)
        
    st.markdown("---") 

    # ------ Weather Impact Analysis ----- 
    st.subheader("Weather Impact on Claim Amounts")
    weather_impact = claims_data.groupby('Weather_Condition').agg({
        'Estimated_Claim_Amount': ['sum', 'mean', 'count'],
        'Ultimate_Claim_Amount': ['sum', 'mean']
    }).round(2)

    weather_impact.columns = ['Est_Total', 'Est_Avg', 'Num_Claims', 'Ult_Total', 'Ult_Avg']
    weather_impact = weather_impact.reset_index().sort_values(by='Ult_Total', ascending=False)

    st.dataframe(weather_impact, use_container_width=True, hide_index=True)

    # ------ Additional Metrics ----- 

    col1, col2, col3 = st.columns(3) 
    with col1: 
        total_estimated = claims_data['Estimated_Claim_Amount'].sum()
        st.metric("Total Estimated Claim Amount", f"£{total_estimated:,.2f}")

    with col2:
        total_ultimate = claims_data['Ultimate_Claim_Amount'].sum()
        st.metric("Total Ultimate Claim Amount", f"£{total_ultimate:,.2f}")

    with col3:
        avg_claim_type = claims_data['Claim_Type'].mode()
        st.metric("Average Claim Type", f"{avg_claim_type[0] if not avg_claim_type.empty else 'N/A'}")

    st.markdown("---")

    

    
