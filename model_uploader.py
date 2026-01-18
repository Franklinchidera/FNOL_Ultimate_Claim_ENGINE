
from huggingface_hub import login, upload_folder

# (optional) Login with your Hugging Face credentials
login()

# Push your model files
upload_folder(folder_path="C:/Users/Testing/OneDrive - hull.ac.uk/Documents/AMDARI/2nd_Project FNOL/FNOL/models", repo_id="Bloodivere/FNOL_Utimate_Claim_Amount", repo_type="model")
