# pages/2_Feedback.py

import streamlit as st
import pandas as pd
from datetime import datetime
import io 

# Import styles and constants from the main app file
try:
    from scanalyze_app import set_app_style, PRIMARY_COLOR, TEXT_COLOR, BACKGROUND_COLOR, SECONDARY_BACKGROUND_COLOR
except ImportError:
    st.error("Could not load styles/constants. Ensure 'scanalyze_app.py' is in the root directory.")
    st.stop()

# Set up storage for feedback (will only persist during the current session)
if 'feedback_records' not in st.session_state:
    st.session_state.feedback_records = []

def main_feedback_page():
    """Renders the Feedback collection form."""
    
    # Check Authentication (same as other pages)
    if not st.session_state.get('logged_in', False):
        st.warning("You must be logged in to access the Feedback page.")
        st.stop()
    
    # Inject CSS (only styling)
    st.markdown(
        f"""
        <style>
        /* Modernized Feedback Form Container */
        .modern-feedback-form {{
            background-color: {SECONDARY_BACKGROUND_COLOR};
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 4px 8px rgba(0, 0, 0, 0.1);
            margin-bottom: 20px;
        }}
        .modern-feedback-form h3 {{
            color: {PRIMARY_COLOR};
            margin-bottom: 20px;
        }}
        .recent-feedback-card {{
            background-color: {BACKGROUND_COLOR};
            padding: 20px;
            border-radius: 10px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.05);
            border: 1px solid #eee;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )
    
    set_app_style() # Apply the main app style
    
    st.title("Feedback & Suggestions 📝")
    st.markdown("We appreciate your input to improve the Scanalyze diagnostic tool.")
    st.markdown("---")

    col_form, col_recent = st.columns([2, 1])

    with col_form:
        st.markdown("<div class='modern-feedback-form'>", unsafe_allow_html=True)
        st.subheader("Submit Your Feedback")
        
        with st.form("feedback_form", clear_on_submit=True):
            
            user_name = st.text_input("Your Name / Email", 
                                       value=st.session_state.get('username', ''),
                                       placeholder="Enter your name or email (optional)")
            
            rating = st.slider("Overall Rating", min_value=1, max_value=5, value=5, 
                                help="How would you rate the usefulness of the tool?")
            
            # --- FIX: Replaced problematic st.radio with stable st.selectbox ---
            feedback_category = st.selectbox("Feedback Category", 
                                             ['General Suggestion', 'Bug Report', 'Feature Request'],
                                             index=0)
            
            comment = st.text_area("Your Comments/Details", 
                                   placeholder="Please describe your experience, suggest a feature, or report a bug...", 
                                   height=150)
            
            submit_feedback = st.form_submit_button("Send Feedback")
        
        if submit_feedback:
            if not comment:
                st.error("Please enter a comment before submitting.")
            else:
                record = {
                    "Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "User": user_name if user_name else "Anonymous",
                    "Rating": rating,
                    "Type": feedback_category, # Use the selected category
                    "Comment": comment
                }
                st.session_state.feedback_records.append(record)
                st.success("Thank you! Your feedback has been recorded for this session.")
        st.markdown("</div>", unsafe_allow_html=True) # End modern-feedback-form

    with col_recent:
        st.subheader("Recent Feedback (Current Session)")
        st.markdown("<div class='recent-feedback-card'>", unsafe_allow_html=True)
        if st.session_state.feedback_records:
            df = pd.DataFrame(st.session_state.feedback_records)
            
            st.dataframe(df[['Date', 'User', 'Rating', 'Type']].tail(3), 
                         use_container_width=True, 
                         hide_index=True)
            
            latest_comment_record = df.iloc[-1]
            st.markdown(f"**Latest Comment by {latest_comment_record['User']} ({latest_comment_record['Date']}):**")
            st.info(f'"{latest_comment_record["Comment"]}"')
        else:
            st.info("No feedback records in the current session.")
        st.markdown("</div>", unsafe_allow_html=True) # End recent-feedback-card


if __name__ == '__main__':
    main_feedback_page()