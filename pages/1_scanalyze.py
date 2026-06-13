# pages/1_Scanalyze.py

import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image
from datetime import datetime
import io 

# Import the necessary functions and constants from the main file
try:
    from scanalyze_app import (
        load_model_params, PRIMARY_COLOR, IMG_SIZE, 
        MODEL_JSON_FILE, set_app_style, CONFIDENCE_THRESHOLD 
    )
except ImportError:
    st.error("Could not import dependencies from main script. Ensure 'scanalyize_app.py' is in the root directory.")
    st.stop()


# --- Disease Information Database (RESTORED DEFINITIONS) ---
def get_disease_info(disease_name):
    """Returns a description for a given otoscopic condition."""
    info = {
        "Chronic Otitis Media": {
            "summary": "Chronic Otitis Media (COM) is a persistent, long-standing inflammation and infection of the middle ear and mastoid cavity. It often involves a perforated tympanic membrane (eardrum) and discharge from the ear, which can lead to progressive hearing loss if untreated. COM is distinct from acute infections due to its chronic, usually painless, nature.",
            "color": "🔴"
        },
        "Acute Otitis Media": {
            "summary": "Acute Otitis Media (AOM) is a rapid onset infection of the middle ear, usually characterized by ear pain, a bulging red eardrum, and sometimes fever. It is caused by bacterial or viral infection and is one of the most common reasons children seek medical attention.",
            "color": "🟠"
        },
        "Cerumen Impaction": {
            "summary": "Cerumen Impaction occurs when earwax (cerumen) builds up and blocks the ear canal. This condition is typically benign but can cause hearing loss, earaches, tinnitus (ringing), or feelings of fullness in the ear. It is highly treatable by professional removal.",
            "color": "🟤"
        },
        "Myringosclerosis": {
            "summary": "Myringosclerosis is the deposition of white calcium plaques on the eardrum (tympanic membrane), often appearing after middle ear infections or trauma. It is usually asymptomatic and does not typically cause significant hearing loss.",
            "color": "⚪"
        },
        "Normal": {
            "summary": "The otoscopic scan appears normal. The eardrum is translucent and intact, with a clear ear canal. There are no signs of inflammation, infection, or unusual fluid accumulation in the middle ear.",
            "color": "🟢"
        }
    }
    return info.get(disease_name, {"summary": "No detailed information available for this condition.", "color": "⚫"})


# --- 1. Preprocessing & Prediction Functions (Unchanged) ---
@st.cache_data
def preprocess_image(image_bytes, target_size=IMG_SIZE):
    """Resizes, converts, and normalizes the image for the model."""
    
    # Aspect Ratio Check Logic 
    try:
        image = Image.open(io.BytesIO(image_bytes))
        width, height = image.size
        
        aspect_ratio = min(width, height) / max(width, height)
        
        if aspect_ratio < 0.80:
             st.error("❌ Invalid Image Upload!")
             st.warning("The uploaded image is not an otoscopic report. Diagnosis requires a valid, near-square image.")
             st.stop() 
             
    except Exception as e:
        st.error(f"Image pre-check failed: {e}")
        st.stop()


    st.info("DEBUG: Starting image preprocessing...")
    try:
        image = Image.open(io.BytesIO(image_bytes)) 
        
        if image.mode != "RGB":
            image = image.convert("RGB")
        
        img_resized = image.resize(target_size)
        
        X_normalized = np.array(img_resized) / 255.0
        X_flat = X_normalized.reshape(1, -1) 
        
        st.info(f"DEBUG: Image flattened. Final shape: {X_flat.shape}")
        return X_flat
    except Exception as e:
        st.error(f"ERROR in final preprocessing: {e}")
        raise 


@st.cache_data
def log_gaussian_pdf(X, mu, sigma_sq):
    """Calculates the log-likelihood of data X given mean (mu) and variance (sigma_sq)."""
    
    epsilon = 1e-4 
    sigma_sq = np.maximum(sigma_sq, epsilon) 
    
    term1 = np.log(2. * np.pi * sigma_sq)
    term2 = ((X - mu) ** 2) / sigma_sq
    
    return -0.5 * np.sum(term1 + term2, axis=1)

@st.cache_data
def predict_naive_bayes_cached(X_flat, model_params):
    """Performs Gaussian Naive Bayes prediction and returns probabilities."""
    st.info("DEBUG: Starting Naive Bayes prediction.")
    
    try:
        log_prior = np.log(model_params["class_prior_"])
        num_classes = model_params["theta_"].shape[0]
        
        log_likelihood = np.zeros((X_flat.shape[0], num_classes))
        
        for i in range(num_classes):
            log_likelihood[:, i] = log_gaussian_pdf(
                X_flat, 
                model_params["theta_"][i, :], 
                model_params["var_"][i, :]
            )

        log_posterior = log_prior + log_likelihood[0, :]
        
        predicted_class_index = np.argmax(log_posterior)
        
        max_log_posterior = np.max(log_posterior)
        stable_log_posterior = log_posterior - max_log_posterior
        
        probabilities = np.exp(stable_log_posterior)
        probabilities = probabilities / np.sum(probabilities) 
        
        st.info("DEBUG: Prediction calculation finished successfully.")
        return predicted_class_index, probabilities
    
    except Exception as e:
        st.error(f"ERROR in predict_naive_bayes_cached: {e}")
        raise 


# --- 2. Main Scanalyze App Logic ---

def scanalyze_main():
    """The main execution function for the diagnostic tool page."""
    
    # --- Check Authentication ---
    if not st.session_state.get('logged_in', False):
        st.warning("You must be logged in to access the diagnostic tool. Please log in from the main page.")
        st.stop()
    
    set_app_style()
        
    # --- B. Load Model ---
    model_params = load_model_params(MODEL_JSON_FILE)
    if model_params is None: 
        st.error("Model parameters could not be loaded. Please ensure 'gaussian_nb_model.json' exists and is valid.")
        st.stop()
    class_names = model_params["classes_"]


    # --- C. Sidebar: Patient Data Input ---
    with st.sidebar:
        st.title(f"👤 Patient Management")
        st.header("Enter Patient Details")
        
        with st.form("patient_form"):
            patient_name = st.text_input("Full Name", placeholder="e.g., Jane Doe") 
            patient_age = st.number_input("Age", min_value=0, max_value=120, step=1, value=0)
            patient_gender = st.selectbox("Gender", ["Male", "Female", "Other"])
            patient_id = st.text_input("Patient ID (Optional)", placeholder="e.g., P-12345")
            
            submit_button = st.form_submit_button(label='Start Scan & Analysis')

        # Logout button
        st.markdown("---")
        if st.button("Logout (Back to Home)", key="page_logout"):
            st.session_state.logged_in = False
            if 'username' in st.session_state:
                del st.session_state.username 
            st.session_state.current_page = 'Home'
            st.switch_page("scanalyze_app.py")


    # --- D. Main Content Area ---
    st.title("Scanalyze: Otoscopic Diagnostic Tool 👂")
    st.markdown(f"**Current Date:** {datetime.now().strftime('%Y-%m-%d')}")
    st.markdown("---")


    # -------------------------------------------------------------
    # --- E. Image Uploader and Prediction Logic ---
    # -------------------------------------------------------------

    col_upload, col_result = st.columns([1, 2])
    
    uploaded_file = None
    with col_upload:
        st.header("1. Upload Otoscopic Image")
        uploaded_file = st.file_uploader(
            "Upload Image (.png, .jpg, .jpeg)",
            type=['png', 'jpg', 'jpeg'],
            key="image_uploader"
        )
        if uploaded_file:
            display_image = Image.open(uploaded_file)
            st.image(display_image, caption='Image to Analyze', use_container_width=True)


    with col_result:
        st.header("2. Analysis Result")
        
        if submit_button and uploaded_file:
            if not patient_name or patient_age == 0:
                st.warning("Please fill in the patient's **Name** and **Age** in the sidebar to proceed.")
            else:
                try:
                    with st.spinner('Analyzing image and generating report...'):
                        
                        # 1. Preprocess Image (Aspect Ratio Check and dimension validation happen here)
                        X_flat = preprocess_image(uploaded_file.getvalue())
                        
                        expected_features = IMG_SIZE[0] * IMG_SIZE[1] * 3 
                        
                        if X_flat.shape[1] != expected_features:
                            st.error(f"🚨 **Dimension Mismatch!** Preprocessed image features ({X_flat.shape[1]}) must match expected model features ({expected_features}).")
                            st.stop()

                        # 3. Perform Prediction
                        predicted_index, probabilities = predict_naive_bayes_cached(X_flat, model_params)
                        
                        # 4. Get results
                        prediction = class_names[predicted_index]
                        confidence = probabilities[predicted_index]
                        
                        
                        # --- Confidence Threshold Check (Outlier Detection) ---
                        if confidence < CONFIDENCE_THRESHOLD:
                            st.error("❌ **Image Not Valid!**")
                            st.warning(f"This image does not appear to be a valid otoscopic scan, or the model's confidence is too low ({confidence*100:.2f}%). Please upload a relevant image.")
                            
                        else:
                            # --- Display Report (SUCCESS) ---
                            st.subheader(f"✅ Diagnosis for {patient_name}")
                            st.metric(label="Predicted Condition", value=f"{prediction}", delta=f"{confidence*100:.2f}% Confidence")
                            
                            # 🚨 FIX: Display Disease Description in a paragraph 🚨
                            disease_info = get_disease_info(prediction)
                            st.markdown(f"### {disease_info['color']} {prediction} Summary")
                            st.info(disease_info['summary'])
                            
                            # Store the record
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

                            st.markdown("---")
                            st.subheader("Probability Distribution")
                        
                            # Chart is now exclusively inside the SUCCESS block.
                            prob_df = pd.DataFrame({
                                'Condition': class_names,
                                'Probability': probabilities
                            }).set_index('Condition')
                            st.bar_chart(prob_df, color=PRIMARY_COLOR)
                        
                    
                except Exception as e:
                    # Catch Analysis Failure, but skip if validation already showed an error
                    error_message = str(e)
                    if "Aspect Ratio Check Failed" not in error_message and "Image pre-check failed" not in error_message:
                        st.error("🚨 **Analysis Failed!** The model could not produce a result.")
                        st.exception(e) 
                        st.info("Please examine the traceback above and the DEBUG messages to check for dimension mismatches or numerical errors.")
                        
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
        st.dataframe(df.sort_values(by='Date', ascending=False), use_container_width=True)
        
        if st.button("Clear All Records", help="This will clear all records for this session only."):
            st.session_state.patient_records = []
            st.rerun()
    else:
        st.info("No patient analysis records found for this session.")

if __name__ == '__main__':
    scanalyze_main()