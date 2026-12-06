import streamlit as st
import pandas as pd
from translations import get_text
from database.supabase_client import get_all_disease, get_all_pest

def dashboard_page(lang, show_navigation):
    show_navigation()
    
    st.title(get_text("dashboard_title", lang))
    
    st.markdown("### Global Analytics")
    
    data_type = st.radio("Select Data to View", ["Disease Data", "Pest Data"], horizontal=True)
    
    if data_type == "Disease Data":
        if get_all_disease:
            data = get_all_disease()
            if not data:
                st.info("No disease records found.")
            else:
                df = pd.DataFrame(data)
                df['district'] = df['users'].apply(lambda x: x.get('district', 'Unknown') if isinstance(x, dict) and x.get('district') else 'Unknown')
                
                # District Filter
                districts = ["All"] + sorted(df['district'].unique().tolist())
                selected_district = st.selectbox("Filter by District", districts, key="dist_filter_disease")
                
                if selected_district != "All":
                    df = df[df['district'] == selected_district]
                
                total_cases = len(df)
                active_districts = df['district'].nunique()
                
                col1, col2 = st.columns(2)
                col1.metric("Total Disease Cases", total_cases)
                col2.metric("Affected Districts (Filtered)", active_districts)
                
                st.subheader("Cases by District")
                if not df.empty:
                    dist_counts = df['district'].value_counts().reset_index()
                    dist_counts.columns = ['District', 'Cases']
                    st.bar_chart(dist_counts.set_index('District'))
                    
                    st.subheader("Data Summary Table")
                    # Aggregate by District, Disease Name
                    table_df = df.groupby(['district', 'disease_name']).agg(
                        Recorded_Cases=('id', 'count'),
                        Validated_Cases=('is_validated', 'sum')
                    ).reset_index()
                    table_df.columns = ["District Name", "Disease", "Recorded Cases", "Validated Cases"]
                    st.dataframe(table_df, use_container_width=True)
                else:
                    st.info("No cases match the selected filter.")
                    
    else:
        if get_all_pest:
            data = get_all_pest()
            if not data:
                st.info("No pest records found.")
            else:
                df = pd.DataFrame(data)
                df['district'] = df['users'].apply(lambda x: x.get('district', 'Unknown') if isinstance(x, dict) and x.get('district') else 'Unknown')
                
                # District Filter
                districts = ["All"] + sorted(df['district'].unique().tolist())
                selected_district = st.selectbox("Filter by District", districts, key="dist_filter_pest")
                
                if selected_district != "All":
                    df = df[df['district'] == selected_district]
                
                total_cases = len(df)
                outbreaks = len(df[df['outbreak_declared'] == True])
                
                col1, col2 = st.columns(2)
                col1.metric("Total Pest Scans", total_cases)
                col2.metric("Outbreaks Declared", outbreaks)
                
                st.subheader("Outbreaks by District")
                outbreak_df = df[df['outbreak_declared'] == True]
                if not outbreak_df.empty:
                    dist_counts = outbreak_df['district'].value_counts().reset_index()
                    dist_counts.columns = ['District', 'Outbreaks']
                    st.bar_chart(dist_counts.set_index('District'))
                else:
                    st.info("No outbreaks declared yet for this selection.")
                    
                st.subheader("Data Summary Table")
                if not df.empty:
                    table_df = df.groupby(['district']).agg(
                        Total_Pest_Scans=('id', 'count'),
                        Outbreaks_Declared=('outbreak_declared', 'sum'),
                        Validated_Cases=('is_validated', 'sum')
                    ).reset_index()
                    table_df.columns = ["District Name", "Total Pest Scans", "Outbreaks Declared", "Validated Cases"]
                    st.dataframe(table_df, use_container_width=True)
                else:
                    st.info("No cases match the selected filter.")
