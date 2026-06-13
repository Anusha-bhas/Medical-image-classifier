import streamlit as st
import numpy as np
import json
from PIL import Image
import os
import pandas as pd
from datetime import datetime

# --- Configuration ---
MODEL_JSON_FILE = 'gaussian_nb_model.json'
IMG_SIZE = (64, 64)
# Colors for the medical theme
PRIMARY_COLOR = "#6A1B9A"  # Deep Purple
BACKGROUND_COLOR = "#FFFFFF" # White
SECONDARY_BACKGROUND_COLOR = "#F3E5F5" # Light Purple
TEXT_COLOR = "#212121" # Dark Grey/Black

# --- 1. Model Loading ---
@st.cache_resource
def load_model_params(json_path):
    """Loads Gaussian Naive Bayes parameters and class names from the JSON file."""
    try:
        with open(json_path, 'r') as f:
            params = json.load(f)
        
        # Convert list parameters back to numpy arrays
        model_params = {
            "class_prior_": np.array(params["class_prior_"]),
            "theta_": np.array(params["theta_"]), # Mean (mu) for each class and feature
            "var_": np.array(params["var_"]),     # Variance (sigma^2) for each class and feature
            "classes_": params["classes_"]
        }
        return model_params
    except FileNotFoundError:
        st.error(f"⚠️ Model file not found at: {json_path}. Please ensure '{MODEL_JSON_FILE}' is in the correct location.")
        return None

# --- 2. Preprocessing & Prediction Functions ---
def preprocess_image(image):
    """Resizes, normalizes, and flattens the image."""
    img_resized = image.convert("RGB").resize(IMG_SIZE)
    X_normalized = np.array(img_resized) / 255.0
    X_flat = X_normalized.reshape(1, -1)
    return X_flat

def log_gaussian_pdf(X, mu, sigma_sq):
    """Calculates the log of the Gaussian Probability Density Function."""
    return -0.5 * np.sum(np.log(2. * np.pi * sigma_sq) + ((X - mu) ** 2) / sigma_sq, axis=1)

def predict_naive_bayes(X_flat, model_params):
    """Performs prediction using the loaded Gaussian Naive Bayes parameters."""
    log_prior = np.log(model_params["class_prior_"])
    log_likelihood = np.zeros((X_flat.shape[0], model_params["theta_"].shape[0]))
    
    for i in range(model_params["theta_"].shape[0]): # Iterate through classes
        log_likelihood[:, i] = log_gaussian_pdf(
            X_flat,
            model_params["theta_"][i, :],
            model_params["var_"][i, :]
        )

    log_posterior = log_prior + log_likelihood[0, :]
    predicted_class_index = np.argmax(log_posterior)
    
    # Calculate probabilities for confidence score display
    stable_log_posterior = log_posterior - np.max(log_posterior)
    probabilities = np.exp(stable_log_posterior)
    probabilities = probabilities / np.sum(probabilities)
    
    return predicted_class_index, probabilities

# --- 3. Streamlit App Layout & Logic ---

def main():
    
    # --- A. Set Theme and Page Config ---
    st.set_page_config(
        page_title="Scanalyze: Otoscopic Diagnostic Tool",
        page_icon="🏥",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # Use markdown to inject custom CSS for the theme
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {BACKGROUND_COLOR};
            color: {TEXT_COLOR};
        }}
        .sidebar .sidebar-content {{
            background-color: {SECONDARY_BACKGROUND_COLOR};
        }}
        /* Targeting the sidebar title/header */
        .st-emotion-cache-12mxf34 {{ 
            color: {PRIMARY_COLOR}; 
        }}
        /* Targeting the main title */
        .st-emotion-cache-10.e1gf3gkx1 {{ 
            color: {PRIMARY_COLOR};
            border-bottom: 2px solid {PRIMARY_COLOR};
            padding-bottom: 5px;
        }}
        .stButton>button {{
            background-color: {PRIMARY_COLOR};
            color: {BACKGROUND_COLOR};
            border-radius: 8px;
            border: 2px solid {PRIMARY_COLOR};
        }}
        .stButton>button:hover {{
            background-color: {SECONDARY_BACKGROUND_COLOR};
            color: {PRIMARY_COLOR};
            border: 2px solid {PRIMARY_COLOR};
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

    # Initialize Session State for Patient Records
    if 'patient_records' not in st.session_state:
        st.session_state.patient_records = []


    # --- B. Load Model ---
    model_params = load_model_params(MODEL_JSON_FILE)
    if model_params is None:
        return
    class_names = model_params["classes_"]


    # --- C. Sidebar: Patient Data Input ---
    with st.sidebar:
        st.title(f"👤 Patient Management")
        st.header("Enter Patient Details")
        
        with st.form("patient_form"):
            patient_name = st.text_input("Full Name")
            patient_age = st.number_input("Age", min_value=0, max_value=120, step=1)
            patient_gender = st.selectbox("Gender", ["Male", "Female", "Other"])
            patient_id = st.text_input("Patient ID (Optional)")
            
            # The 'Analyze' button will be used to submit the form data
            submit_button = st.form_submit_button(label='Start Scan & Analysis')

    # --- D. Main Content Area ---
    st.title("Scanalyze: Otoscopic Diagnostic Tool 👂")
    st.markdown(f"**Current Date:** {datetime.now().strftime('%Y-%m-%d')}")
    st.markdown("---")


    # -------------------------------------------------------------
    # --- E. Image Uploader and Prediction Logic ---
    # -------------------------------------------------------------

    col_upload, col_result = st.columns([1, 2])
    
    with col_upload:
        st.header("1. Upload Otoscopic Image")
        uploaded_file = st.file_uploader(
            "Upload Image (.png, .jpg, .jpeg)",
            type=['png', 'jpg', 'jpeg']
        )
        if uploaded_file:
            image = Image.open(uploaded_file)
            st.image(image, caption='Image to Analyze', use_column_width=True)

    with col_result:
        st.header("2. Analysis Result")
        
        # Check if we have a submitted form AND an uploaded file
        if submit_button and uploaded_file:
            if not patient_name or patient_age == 0:
                st.warning("Please fill in the patient's **Name** and **Age** in the sidebar to proceed.")
            else:
                with st.spinner('Analyzing image and generating report...'):
                    # 1. Preprocess
                    X_flat = preprocess_image(image)
                    
                    # 2. Predict
                    predicted_index, probabilities = predict_naive_bayes(X_flat, model_params)
                    
                    # 3. Get results
                    prediction = class_names[predicted_index]
                    confidence = probabilities[predicted_index]
                
                # --- Display Report ---
                st.subheader(f"✅ Diagnosis for {patient_name}")
                
                # Use a large, clear markdown box for the final prediction
                st.markdown(
                    f"""
                    <div style="background-color: {SECONDARY_BACKGROUND_COLOR}; padding: 20px; border-radius: 10px; border: 2px solid {PRIMARY_COLOR};">
                        <h4 style="color: {PRIMARY_COLOR}; margin-top: 0;">**Identified Condition:**</h4>
                        <h2 style="color: {TEXT_COLOR}; margin-bottom: 0;">{prediction}</h2>
                        <hr style="border-top: 1px solid #ccc;">
                        <p style="margin-bottom: 0;">**Model Confidence:** {confidence*100:.2f}%</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                
                # Store the record in session state
                record = {
                    "Date": datetime.now().strftime("%Y-%m-%d %H:%M"),
                    "ID": patient_id if patient_id else "N/A",
                    "Name": patient_name,
                    "Age": patient_age,
                    "Gender": patient_gender,
                    "Prediction": prediction,
                    "Confidence": f"{confidence*100:.2f}%"
                }
                st.session_state.patient_records.append(record)

                st.success("Patient record saved to session history.")

        elif uploaded_file:
            st.info("Please enter patient details in the sidebar and click 'Start Scan & Analysis' to run the diagnosis.")
        else:
            st.info("Upload an otoscopic image to begin analysis.")


    # -------------------------------------------------------------
    # --- F. Patient Records Display ---
    # -------------------------------------------------------------
    st.markdown("---")
    st.header("Patient History Records")
    
    if st.session_state.patient_records:
        df = pd.DataFrame(st.session_state.patient_records)
        # Display the table, showing the latest entry first
        st.dataframe(df.sort_values(by='Date', ascending=False), use_container_width=True)
        
        if st.button("Clear All Records", help="This will clear all records for this session only."):
            st.session_state.patient_records = []
            # Crucial for Streamlit to update the state immediately
            st.experimental_rerun() 
    else:
        st.info("No patient analysis records found for this session.")

if __name__ == '__main__':
    main()