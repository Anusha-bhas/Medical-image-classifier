import streamlit as st
import numpy as np
import json
from PIL import Image
import pandas as pd
from datetime import datetime

# --- Configuration & Styling ---

MODEL_JSON_FILE = 'gaussian_nb_model.json'
IMG_SIZE = (64, 64)
PRIMARY_COLOR = "#6A1B9A"  # Deep Purple
BACKGROUND_COLOR = "#FFFFFF" # White
SECONDARY_BACKGROUND_COLOR = "#F3E5F5" # Light Purple
TEXT_COLOR = "#212121" # Dark Grey/Black

# Page setup

st.set_page_config(
page_title="Scanalyze | Otoscopic AI",
page_icon="⚕️",
layout="wide",
initial_sidebar_state="expanded",
)

st.markdown(f""" <style>
.stApp {{
background-color: {BACKGROUND_COLOR};
color: {TEXT_COLOR};
}}
.stSidebar {{
background-color: {SECONDARY_BACKGROUND_COLOR};
}}
.stButton>button {{
background-color: {PRIMARY_COLOR};
color: white;
border-radius: 8px;
border: none;
padding: 10px 20px;
box-shadow: 2px 2px 5px rgba(0, 0, 0, 0.2);
}}
.stButton>button:hover {{
background-color: #9C27B0;
}}
.info-box {{
background-color: white;
padding: 20px;
border-radius: 10px;
box-shadow: 0px 2px 6px rgba(0,0,0,0.1);
margin-bottom: 20px;
}} </style>
""", unsafe_allow_html=True)

# --- Load Model Parameters ---

@st.cache_resource
def load_model_params(json_path):
try:
with open(json_path, 'r') as f:
params = json.load(f)
return {
"class_prior_": np.array(params["class_prior_"]),
"theta_": np.array(params["theta_"]),
"var_": np.array(params["var_"]),
"classes_": params["classes_"]
}
except Exception as e:
st.error(f"⚠️ Error loading model: {e}")
st.stop()

# --- Prediction Simulation ---

def simulate_naive_bayes(features):
model_params = st.session_state.model_params
priors, thetas, variances, class_names = (
model_params["class_prior_"],
model_params["theta_"],
model_params["var_"],
model_params["classes_"],
)

```
log_likelihoods = []
for i in range(len(class_names)):
    log_prob = -0.5 * np.sum(
        np.log(2. * np.pi * variances[i]) + ((features - thetas[i]) ** 2) / variances[i]
    )
    log_likelihoods.append(log_prob)

log_posteriors = np.log(priors) + np.array(log_likelihoods)
max_log = np.max(log_posteriors)
probs = np.exp(log_posteriors - max_log)
probabilities = probs / np.sum(probs)

pred_index = np.argmax(probabilities)
return class_names[pred_index], probabilities, class_names
```

# --- Preprocess Image ---

def preprocess_image(image_bytes):
image = Image.open(image_bytes).convert('L')
image = image.resize(IMG_SIZE)
img_array = np.array(image, dtype=np.float32) / 255.0
return img_array.flatten()

# --- Main Application ---

def main():
if 'model_params' not in st.session_state:
st.session_state.model_params = load_model_params(MODEL_JSON_FILE)
if 'patient_records' not in st.session_state:
st.session_state.patient_records = []

```
st.title("Scanalyze: Otoscopic Image Analysis 👂")
st.write("Upload an otoscopic image and fill patient details for analysis.")

# Patient info entry in white box
with st.container():
    st.markdown('<div class="info-box">', unsafe_allow_html=True)
    st.subheader("Patient Information")
    patient_name = st.text_input("Patient Name (required)")
    patient_email = st.text_input("Email (optional)")
    patient_id = st.text_input("Patient ID (required)")
    notes = st.text_area("Clinical Notes", height=100)
    st.markdown('</div>', unsafe_allow_html=True)

# Sidebar upload
with st.sidebar:
    st.header("Upload Otoscopic Image")
    uploaded_file = st.file_uploader("Upload (JPEG, PNG)", type=["jpg", "jpeg", "png"])
    analyze_button = st.button("Start Scan & Analysis 🔬")

if uploaded_file:
    st.subheader("Uploaded Otoscopic Image")
    st.image(uploaded_file, caption="Input Image", width=200)

if analyze_button:
    if uploaded_file and patient_name and patient_id:
        with st.spinner("Analyzing..."):
            features = preprocess_image(uploaded_file)
            prediction, probabilities, class_names = simulate_naive_bayes(features)
            pred_prob = probabilities[class_names.index(prediction)]

        st.success("✅ Analysis Complete!")
        st.markdown(
            f"""
            <div style="padding:15px; border-radius:10px; background-color:{SECONDARY_BACKGROUND_COLOR};">
                <h4 style="color:{PRIMARY_COLOR};">Predicted Condition: {prediction}</h4>
                <p>Confidence: {pred_prob*100:.2f}%</p>
            </div>
            """, unsafe_allow_html=True
        )

        # Save record
        record = {
            'Date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'Patient Name': patient_name,
            'Email': patient_email if patient_email else "-",
            'Patient ID': patient_id,
            'Predicted Condition': prediction,
            'Confidence (%)': f'{pred_prob*100:.2f}',
            'Clinical Notes': notes[:50] + '...' if len(notes) > 50 else notes,
        }
        st.session_state.patient_records.append(record)

        st.subheader("Probability Distribution")
        prob_df = pd.DataFrame({"Condition": class_names, "Probability": probabilities}).set_index("Condition")
        st.bar_chart(prob_df)
    else:
        st.error("Please provide Patient Name, Patient ID, and upload an image.")

# Patient history records
st.markdown("---")
st.header("Patient History Records")
if st.session_state.patient_records:
    df = pd.DataFrame(st.session_state.patient_records)
    st.dataframe(df.sort_values(by="Date", ascending=False), use_container_width=True)
    if st.button("Clear All Records"):
        st.session_state.patient_records = []
        st.rerun()
else:
    st.info("No patient records yet.")
```

if **name** == "**main**":
main()
