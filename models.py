import joblib 
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import  mean_squared_error 

### Model and Feature Paths

MODEL_PATH = "models/best_model.pkl"
FEATURES_PATH = "models/feature_columns.pkl"    

FEATURES = [
    "Claims_Type", "Estimated_Claim_Amount", "Traffic_Conditions", "Weather_Conditions",
    "Vehicle_Type", "Vehicle_Year", "Driver_Age", "Lincense_Duration", "FNOL_Delay", "Settlement_Days"
]

TARGET = "Ultimate_Claim_Amount"

#----- Load Model and Features -----
def load_model():
    with open(MODEL_PATH, "rb") as f:
        model = joblib.load(MODEL_PATH)
    with open(FEATURES_PATH, "rb") as f:
        feature_columns = joblib.load(f)
    return model, feature_columns

# REPO_ID = "Bloodivere/ultimate_claim_cost_model"
# MODEL_FILENAME = "best_model.pk1"
# FEATURES_FILENAME = "feature_columns.pkl"

# def load_model():
#     from huggingface_hub import hf_hub_download

#     # Download model file
#     model_path = hf_hub_download(
#         repo_id=REPO_ID,
#         filename=MODEL_FILENAME
#     )

#     # Download features file
#     features_path = hf_hub_download(
#         repo_id=REPO_ID,
#         filename=FEATURES_FILENAME
#     )

#     # Load artifacts
#     model = joblib.load(model_path)
#     feature_columns = joblib.load(features_path)

#     return model, feature_columns



def save_model(model, versioned=False): 
    if versioned: 
        # Find next available version number
        version = 1 
        while os.path.exists(f"models/best_model_v{version}.pk1"):
            version += 1
        path = f"models/best_model_v{version}.pk1"
    else: 
        path = MODEL_PATH 
        with open(path, "wb") as f:
            joblib.dump(model, f)
        return path 
    

def winsorize(df, column):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    df[column] = df[column].clip(lower_bound, upper_bound)
    return df 

def retrain_model(new_data): 

    new_data = new_data.copy()  #Prevent side effects 

    #Derive features 
    new_data['Driver_Age'] = (pd.to_datetime(new_data['Accident_Date']) - pd.to_datetime(new_data['Date_of_Birth'])).dt.days //365
    new_data['License_Duration'] = (pd.to_datetime(new_data['Accident_Date']) - pd.to_datetime(new_data['Full_License_Issue_Date'])).dt.days //365
    new_data['FNOL_Delay'] = (pd.to_datetime(new_data['FNOL_Date']) - pd.to_datetime(new_data['Accident_Date'])).dt.days
    new_data['Settlement_Days'] = (pd.to_datetime(new_data['Settlement_Date']) - pd.to_datetime(new_data['FNOL_Date'])).dt.days

    #Fix outliers using your winsorization function 
    outlier_columns = ['Estimated_Claim_Amount', 'Ultimate_Claim_Amount',
                        'FNOL_Delay', 'Settlement_Days'] 
    
    for col in outlier_columns: 
        new_data = winsorize(new_data, col) 

    #Log transform target  - safe here 
    new_data['Ultimate_Claim_Amount'] = np.log1p(new_data['Ultimate_Claim_Amount'])

    #Features and Target 
    feature = [
        "Claims_Type", "Estimated_Claim_Amount", "Traffic_Conditions", "Weather_Conditions",
        "Vehicle_Type", "Vehicle_Year", "Driver_Age", "License_Duration" 
    ]
    target = "Ultimate_Claim_Amount"

    #Fix : Must wrap target in list
    new_data = new_data[feature + [target]] 

    #One-hot encoding categorical variables
    categorical_cols = ["Claims_Type", "Traffic_Conditions", "Weather_Conditions", "Vehicle_Type"]

    new_data = pd.get_dummies(new_data, columns=categorical_cols, drop_first=True, dtype=int)

    #load production model 
    prod_model = load_model() 

    #Important Fix: Align new data with production model features
    expected_cols = list(prod_model.feature_names_in_) 
    new_data = new_data.reindex(columns=expected_cols + [target], fill_value=0)

    X = new_data.drop(columns=[target])
    Y = new_data[target]

    #Train/Test Split
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.2, random_state=42
    )


    #Evaluate Production Model on New Data
    Y_pred_prod = prod_model.predict(X_test)
    rmse_prod = mean_squared_error(Y_test, Y_pred_prod, squared=False) 

    #Train New Model with same Parameters
    new_model = RandomForestRegressor(**prod_model.get_params())
    new_model.fit(X_train, Y_train)

    Y_pred_new = new_model.predict(X_test)
    rmse_new = mean_squared_error(Y_test, Y_pred_new, squared=False)

    #Promote new model if better
    promoted = False
    if rmse_new < rmse_prod:
        save_model(new_model)
        promoted = True

    return {
        "rmse_old": rmse_prod,
        "rmse_new": rmse_new,
        "promoted": promoted
    }