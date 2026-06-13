import streamlit as st
import numpy as np
import json
from PIL import Image
import os
import pandas as pd
from datetime import datetime

# --- A. Set Page Config (MUST BE FIRST STREAMLIT COMMAND!) ---
st.set_page_config(
    page_title="Scanalyze: Otoscopic Diagnostic Tool",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Configuration ---
MODEL_JSON_FILE = 'gaussian_nb_model.json' 
ACCOUNTS_JSON_FILE = 'user_accounts.json' 
IMG_SIZE = (64, 64)
# Colors for the medical theme (Green Theme)
PRIMARY_COLOR = "#00796B"        # Teal Green
BACKGROUND_COLOR = "#FFFFFF"     # White (Main Background)
SECONDARY_BACKGROUND_COLOR = "#E0F2F1" # Light Mint (Sidebar/Accent Background)
TEXT_COLOR = "#212121"           # Dark Grey/Black (Text Color for main content)
INPUT_BG_COLOR = "#FFFFFF"       # Explicitly setting input background to White
CONFIDENCE_THRESHOLD = 0.999999 

# --- Model & Account Loading/Saving (Unchanged) ---

@st.cache_resource 
def load_model_params(json_path):
    """Loads Gaussian Naive Bayes parameters and class names from the JSON file."""
    try:
        with open(json_path, 'r') as f:
            params = json.load(f)
        
        required_keys = ["class_prior_", "theta_", "var_", "classes_"]
        if not all(key in params for key in required_keys):
            st.error(f"Model JSON is missing required keys: {', '.join(k for k in required_keys if k not in params)}")
            return None

        model_params = {
            "class_prior_": np.array(params["class_prior_"]),
            "theta_": np.array(params["theta_"]),
            "var_": np.array(params["var_"]),
            "classes_": params["classes_"]
        }
        return model_params
    except FileNotFoundError:
        st.error(f"Model file not found at: {json_path}")
        return None
    except json.JSONDecodeError:
        st.error(f"Error decoding JSON from model file: {json_path}. Check file integrity.")
        return None
    except Exception as e:
        st.error(f"An unexpected error occurred while loading model: {e}")
        return None


def load_accounts(json_path):
    """Loads accounts from a JSON file, or creates one if not found."""
    try:
        with open(json_path, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        default_accounts = {"admin": {"password": "admin", "name": "System Administrator"}}
        with open(json_path, 'w') as f:
            json.dump(default_accounts, f, indent=4)
        return default_accounts
    except json.JSONDecodeError:
        st.error(f"Error decoding user accounts JSON file. Using default admin account.")
        return {"admin": {"password": "admin", "name": "System Administrator"}}

def save_accounts(json_path, accounts_data):
    """Saves the current accounts data to the JSON file."""
    try:
        with open(json_path, 'w') as f:
            json.dump(accounts_data, f, indent=4)
    except Exception as e:
        st.error(f"Failed to save user account data: {e}")


# --- Custom Theme/Style Helper (FINAL BUTTON TEXT FIX) ---
def set_app_style():
    """Sets the custom Streamlit theme (CSS injection only)."""
    st.markdown(
        f"""
        <style>
        .stApp {{ background-color: {BACKGROUND_COLOR}; color: {TEXT_COLOR}; }}
        .sidebar .sidebar-content {{ background-color: {SECONDARY_BACKGROUND_COLOR}; }}
        
        /* Label Visibility */
        label {{ color: {TEXT_COLOR} !important; }}
        .stSidebar label {{ color: #FFFFFF !important; }}

        /* Input fields White background with Black text (Universal) */
        div[data-baseweb="input"] input,
        div[data-baseweb="select"] input,
        div[data-baseweb="base-input"] input {{
            background-color: {INPUT_BG_COLOR} !important; 
            color: {TEXT_COLOR} !important; 
            border: 1px solid #ccc !important; 
            border-radius: 4px;
        }}
        
        .stSidebar form > div:last-child > div:last-child {{
            padding: 0; 
            margin-top: 1rem; 
        }}
        
        /* 🚨 FINAL BUTTON FIX: Button background is PRIMARY_COLOR (Teal Green) and text is WHITE 🚨 */
        .stButton>button {{
            background-color: {PRIMARY_COLOR}; /* Teal Green background */
            color: {BACKGROUND_COLOR} !important; /* Forces text color to White */
            border-radius: 8px; 
            border: 2px solid {PRIMARY_COLOR};
            padding: 10px 20px;
            font-weight: bold;
        }}
        .stButton>button:hover {{
            background-color: {SECONDARY_BACKGROUND_COLOR}; 
            color: {PRIMARY_COLOR} !important; 
            border: 2px solid {PRIMARY_COLOR};
        }}
        
        /* Error/Warning Text Visibility */
        div[data-testid="stAlert"] * {{
            color: {TEXT_COLOR} !important; 
        }}
        
        /* General styling */
        h1, h2, h3, h4, h5, h6 {{ color: {PRIMARY_COLOR}; }}
        
        .centered-container {{
            display: flex; flex-direction: column; align-items: center; justify-content: center;
            padding: 2rem; text-align: center;
        }}
        
        .st-emotion-cache-18ni2z5.ezrtsby2 {{ visibility: hidden; }}
        </style>
        """,
        unsafe_allow_html=True
    )

# --- Navigation and State Management (Unchanged) ---

def initialize_state():
    """Initializes session state variables and loads accounts from file."""
    if 'logged_in' not in st.session_state:
        st.session_state.logged_in = False
    if 'current_page' not in st.session_state:
        st.session_state.current_page = 'Home'
    if 'patient_records' not in st.session_state:
        st.session_state.patient_records = []
        
    if 'accounts' not in st.session_state:
        st.session_state.accounts = load_accounts(ACCOUNTS_JSON_FILE)
    
    if 'login_status_message' not in st.session_state:
        st.session_state.login_status_message = ""
    
    if 'feedback_records' not in st.session_state:
        st.session_state.feedback_records = []

def nav_to(page_name):
    """Handles state update and rerun. Reloads accounts if navigating to Login."""
    st.session_state.current_page = page_name
    
    if page_name == 'Login':
        st.session_state.accounts = load_accounts(ACCOUNTS_JSON_FILE)
        
    st.rerun() 

# --- Page Functions (Authentication Logic - Unchanged) ---

def render_home_page():
    """Landing Page/Home Page."""
    set_app_style()
    st.markdown("<div class='centered-container'>", unsafe_allow_html=True)
    st.title("Welcome to Scanalyze 🏥")
    st.subheader("Your AI-Powered Otoscopic Diagnostic Tool")
    
    st.image("https://images.unsplash.com/photo-1576092045667-f277a28e7751?ixlib=rb-4.0.3&ixid=M3wxMjA3fDB8MHxwaG90by1wYWdlfHx8fGVufDB8fHx8fA%3D%3D&auto=format&fit=crop&w=1770&q=80", 
             caption="Accurate and swift diagnosis for ear conditions.", use_container_width=True)

    st.write("""
        Scanalyze provides a quick and reliable preliminary analysis of otoscopic images 
        using a Gaussian Naive Bayes model. **Please log in or sign up to access the diagnostic tool.**
    """)
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Log In", use_container_width=True):
            st.session_state.login_status_message = ""
            nav_to('Login')
    with col2:
        if st.button("Sign Up", use_container_width=True):
            st.session_state.login_status_message = ""
            nav_to('SignUp')
    
    st.markdown("---")
    st.markdown("Powered by Streamlit & Machine Learning.")
    st.markdown("</div>", unsafe_allow_html=True)


def render_login_page():
    """Login Page with account check and specific error display."""
    set_app_style()
    
    if st.session_state.logged_in:
        st.switch_page("pages/1_Scanalyze.py")
        return
        
    st.markdown("<div class='centered-container'>", unsafe_allow_html=True)
    st.title("User Login")
    st.subheader("Access the Scanalyze Diagnostic Tool")
    
    if st.session_state.login_status_message:
        st.error(st.session_state.login_status_message)
        st.session_state.login_status_message = ""

    with st.form("login_form"):
        username = st.text_input("Username (e.g., email)", placeholder="Enter your email")
        password = st.text_input("Password", type="password", placeholder="Enter your password")
        
        login_button = st.form_submit_button("Log In")

    if login_button:
        # --- AUTHENTICATION CHECK ---
        if username in st.session_state.accounts:
            if st.session_state.accounts[username]['password'] == password:
                st.session_state.logged_in = True
                st.session_state.username = username 
                st.success("Login successful! Redirecting to Scanalyze tool...")
                st.switch_page("pages/1_Scanalyze.py")
            else:
                st.session_state.login_status_message = "Login Failed: Wrong password."
                st.rerun()
        else:
            st.session_state.login_status_message = "Login Failed: No account created with that username."
            st.rerun()
        
    st.markdown("---")
    
    col_links = st.columns(2)
    with col_links[0]:
        if st.button("Forgot Password?", key='forgot_link'):
            st.warning("Password recovery is simulated. Navigating to recovery page...")
            st.session_state.login_status_message = ""
            nav_to('ForgotPassword')
    with col_links[1]:
        if st.button("Need an Account? Sign Up", key='signup_link'):
            st.session_state.login_status_message = ""
            nav_to('SignUp')
    
    if st.button("Back to Home", key='home_link'):
        st.session_state.login_status_message = ""
        nav_to('Home')
        
    st.markdown("</div>", unsafe_allow_html=True)


def render_signup_page():
    """Sign Up Page with account creation."""
    set_app_style()
    
    if st.session_state.login_status_message:
        st.session_state.login_status_message = ""
        
    st.markdown("<div class='centered-container'>", unsafe_allow_html=True)
    st.title("Create New Account")
    st.subheader("Join the Scanalyze Platform")
    
    with st.form("signup_form"):
        full_name = st.text_input("Full Name", placeholder="Enter your full name")
        email = st.text_input("Email (Used as Username)", placeholder="Enter your email")
        password = st.text_input("Create Password", type="password", placeholder="Create a password")
        confirm_password = st.text_input("Confirm Password", type="password", placeholder="Confirm your password")
        
        signup_button = st.form_submit_button("Sign Up")
        
    if signup_button:
        # --- REGISTRATION CHECK ---
        if not full_name or not email or not password or not confirm_password:
            st.error("Please fill in all fields.")
        elif password != confirm_password:
            st.error("Passwords do not match.")
        elif email in st.session_state.accounts:
            st.error("This email is already registered.")
        else:
            # Register the new account and SAVE to file
            st.session_state.accounts[email] = {"password": password, "name": full_name}
            save_accounts(ACCOUNTS_JSON_FILE, st.session_state.accounts) # SAVE ACCOUNT
            st.success(f"Account for {full_name} created successfully! Please log in.")
            
            nav_to('Login')

    st.markdown("---")
    if st.button("Already have an account? Log In"):
        nav_to('Login')
    if st.button("Back to Home", key='signup_home_link'):
        nav_to('Home')
        
    st.markdown("</div>", unsafe_allow_html=True)


def render_forgot_password_page():
    """Forgot Password Page (Simulated)."""
    set_app_style()
    
    if st.session_state.login_status_message:
        st.session_state.login_status_message = ""
        
    st.markdown("<div class='centered-container'>", unsafe_allow_html=True)
    st.title("Forgot Password")
    st.subheader("Recovery is simulated.")
    
    with st.form("forgot_password_form"):
        st.text_input("Enter your registered Email", placeholder="Enter your registered email")
        send_reset_button = st.form_submit_button("Send Reset Link")
        
    if send_reset_button:
        st.info("A password reset link has been sent to your email. Check your spam folder if you don't see it.")
        if st.button("Simulate Reset Link Click (Go to Reset Page)"):
            nav_to('ResetPassword')
            
    st.markdown("---")
    if st.button("Back to Login"):
        nav_to('Login')
    if st.button("Back to Home", key='forgot_home_link'):
        nav_to('Home')
        
    st.markdown("</div>", unsafe_allow_html=True)


def render_reset_password_page():
    """Reset Password Page (Placeholder)."""
    set_app_style()
    
    if st.session_state.login_status_message:
        st.session_state.login_status_message = ""
        
    st.markdown("<div class='centered-container'>", unsafe_allow_html=True)
    st.title("Reset Password")
    st.subheader("Functionality is simulated.")
    
    with st.form("reset_password_form"):
        st.text_input("New Password", type="password", placeholder="Enter your new password")
        st.text_input("Confirm New Password", type="password", placeholder="Confirm new password")
        reset_button = st.form_submit_button("Reset Password")
        
    if reset_button:
        st.success("Your password has been successfully reset! Please log in with your new password.")
        nav_to('Login')
        
    if st.button("Back to Login"):
        nav_to('Login')

    st.markdown("</div>", unsafe_allow_html=True)


# --- Main Application Router ---

def main_router():
    initialize_state()
    
    if st.session_state.logged_in:
        set_app_style() 
        
        st.switch_page("pages/1_Scanalyze.py")

    else:
        set_app_style()
        
        page_map = {
            'Home': render_home_page,
            'Login': render_login_page,
            'SignUp': render_signup_page,
            'ForgotPassword': render_forgot_password_page,
            'ResetPassword': render_reset_password_page
        }
        
        page_map.get(st.session_state.current_page, render_login_page)()

if __name__ == '__main__':
    main_router()