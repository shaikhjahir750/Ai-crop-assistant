import streamlit as st
from translations import get_text

def show_navigation(lang, logout):
    user_name = st.session_state.user.get('name', 'User') if isinstance(st.session_state.user, dict) else 'User'
    st.sidebar.title(get_text("sidebar_welcome", lang, name=user_name))
    st.sidebar.markdown("---")
    
    if st.session_state.user.get('is_admin'):
        st.sidebar.subheader("Admin Menu")
        if st.sidebar.button(get_text("sidebar_dashboard", lang)):
            st.session_state.page = "dashboard"
            st.rerun()
            
        if st.sidebar.button("Admin Panel"):
            st.session_state.page = "admin_panel"
            st.rerun()
    else:
        if st.sidebar.button(get_text("sidebar_dashboard", lang)):
            st.session_state.page = "dashboard"
            st.rerun()
            
        if st.sidebar.button(get_text("sidebar_disease", lang)):
            st.session_state.page = "disease_detection"
            st.rerun()
            
        if st.sidebar.button(get_text("sidebar_crop", lang)):
            st.session_state.page = "crop_recommendation"
            st.rerun()
            
        pest_label = "Pest Detection" if lang == "en" else ("कीट का पता लगाना" if lang == "hi" else "कीटक शोध")
        if st.sidebar.button(pest_label):
            st.session_state.page = "pest_detection"
            st.rerun()

        farmbot_label = get_text("sidebar_farmbot", lang)
        if st.sidebar.button(farmbot_label):
            st.session_state.page = "farmbot"
            st.rerun()
            
        history_label = "History" if lang == "en" else ("इतिहास" if lang == "hi" else "इतिहास")
        if st.sidebar.button(history_label):
            st.session_state.page = "history"
            st.rerun()
            
    st.sidebar.markdown("---")
    if st.sidebar.button(get_text("sidebar_logout", lang)):
        logout()
        st.rerun()
