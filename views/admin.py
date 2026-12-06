import streamlit as st
import pandas as pd

def admin_panel_page(show_navigation, get_unvalidated_disease, get_unvalidated_pest, mark_validated):
    show_navigation()
    if not st.session_state.user.get('is_admin'):
        st.error("Access Denied.")
        return
        
    st.title("Admin Validation Panel")
    
    tab1, tab2 = st.tabs(["Disease Validation Queue", "Pest Validation Queue"])
    
    with tab1:
        st.subheader("Pending Disease Validations")
        unvalidated = get_unvalidated_disease() if get_unvalidated_disease else []
        if not unvalidated:
            st.info("All disease detections have been validated.")
        else:
            df_unval = pd.DataFrame(unvalidated)
            df_unval['user_name'] = df_unval['users'].apply(lambda x: x.get('name', 'Unknown') if isinstance(x, dict) else 'Unknown')
            
            for idx, row in df_unval.iterrows():
                with st.expander(f"Detection {row['id'][:8]} - {row['disease_name']} ({row['user_name']})"):
                    st.write(f"**Date:** {row['created_at']}")
                    st.write(f"**Confidence:** {row['confidence']}")
                    st.write(f"**Severity:** {row['severity']}")
                    if row.get('image_url'):
                        with st.expander("View Uploaded Image"):
                            st.image(row['image_url'], width=300)
                    
                    notes = st.text_area("Admin Notes", key=f"notes_d_{row['id']}")
                    if st.button("Mark as Validated", key=f"btn_d_{row['id']}"):
                        if mark_validated("crop_disease_analysis", row['id'], notes):
                            st.success("Validated successfully!")
                            st.rerun()
                            
    with tab2:
        st.subheader("Pending Pest Validations")
        unvalidated = get_unvalidated_pest() if get_unvalidated_pest else []
        if not unvalidated:
            st.info("All pest detections have been validated.")
        else:
            df_unval = pd.DataFrame(unvalidated)
            df_unval['user_name'] = df_unval['users'].apply(lambda x: x.get('name', 'Unknown') if isinstance(x, dict) else 'Unknown')
            
            for idx, row in df_unval.iterrows():
                with st.expander(f"Detection {row['id'][:8]} - {row['pest_count']} pests ({row['user_name']})"):
                    st.write(f"**Date:** {row['created_at']}")
                    st.write(f"**Outbreak Declared:** {row['outbreak_declared']}")
                    st.write("**Detected Pests Breakdown:**")
                    st.json(row.get('detected_pests', {}))
                    if row.get('image_url'):
                        with st.expander("View Uploaded Image"):
                            st.image(row['image_url'], width=300)
                        
                    notes = st.text_area("Admin Notes", key=f"notes_p_{row['id']}")
                    if st.button("Mark as Validated", key=f"btn_p_{row['id']}"):
                        if mark_validated("pest_detection_outbreak", row['id'], notes):
                            st.success("Validated successfully!")
                            st.rerun()
