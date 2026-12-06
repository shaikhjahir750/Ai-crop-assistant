import streamlit as st
import pandas as pd

def history_page(lang, show_navigation, get_user_disease_history, get_user_pest_history):
    show_navigation()
    history_title = "Your Scan History" if lang == "en" else ("आपका स्कैन इतिहास" if lang == "hi" else "तुमचा स्कॅन इतिहास")
    st.title(history_title)
    
    st.subheader("Disease Scans")
    d_history = get_user_disease_history(st.session_state.user['id']) if get_user_disease_history else []
    if d_history:
        st.dataframe(pd.DataFrame(d_history)[['created_at', 'disease_name', 'confidence', 'severity', 'is_validated']])
    else:
        st.info("No disease scans found.")
        
    st.subheader("Pest Scans")
    p_history = get_user_pest_history(st.session_state.user['id']) if get_user_pest_history else []
    if p_history:
        st.dataframe(pd.DataFrame(p_history)[['created_at', 'pest_count', 'outbreak_declared', 'is_validated']])
    else:
        st.info("No pest scans found.")
