import streamlit as st
from translations import get_text

def login_page(lang, sign_in, admin_sign_in, get_supabase_client):
    # Center the form
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.title(get_text("title", lang))
        st.subheader(get_text("subtitle", lang))
        
        # Simple login form in a container
        with st.container():
            st.subheader(get_text("login", lang))
            
            # Form fields
            email = st.text_input(get_text("email_address", lang), placeholder=get_text("enter_email", lang))
            password = st.text_input(get_text("password", lang), type="password", placeholder=get_text("enter_password", lang))
            
            # Role selection
            role = st.selectbox("Role", ["User", "Admin"])
            
            if st.button(get_text("login", lang), use_container_width=True):
                if not email or not password:
                    st.warning(get_text("fill_all_fields", lang))
                else:
                    if get_supabase_client is not None and sign_in is not None and get_supabase_client():
                        try:
                            if role == "Admin":
                                resp = admin_sign_in(email, password)
                                if resp and resp.get('user'):
                                    st.success("Admin login successful!")
                                    st.session_state.user = resp['user']
                                    st.session_state.page = "dashboard"
                                    st.rerun()
                                else:
                                    st.error("Invalid Admin credentials.")
                            else:
                                resp = sign_in(email, password)
                                if resp and resp.get('user'):
                                    st.success(get_text("login_success", lang))
                                    st.session_state.user = resp['user']
                                    
                                    # Fetch user profile to get the name
                                    try:
                                        res = get_supabase_client().table('users').select('name,is_admin').eq('id', resp['user']['id']).execute()
                                        if res.data and len(res.data) > 0:
                                            st.session_state.user['name'] = res.data[0].get('name', 'User')
                                            st.session_state.user['is_admin'] = res.data[0].get('is_admin', False)
                                        else:
                                            st.session_state.user['name'] = 'User'
                                            st.session_state.user['is_admin'] = False
                                    except Exception as db_err:
                                        print(f"Could not fetch user profile: {db_err}")
                                        st.session_state.user['name'] = 'User'
                                        st.session_state.user['is_admin'] = False
                                        
                                    st.session_state.page = "dashboard"
                                    st.rerun()
                                else:
                                    st.error(get_text("error_invalid_credentials", lang))
                        except Exception as e:
                            if "Invalid login credentials" in str(e):
                                st.error(get_text("error_invalid_credentials", lang))
                            else:
                                st.error(f"{get_text('error_invalid_credentials', lang)}: {e}")
                    else:
                        detail = ""
                        try:
                            from database import supabase_client as _sc
                            if getattr(_sc, "last_client_error", None):
                                detail = f" ({_sc.last_client_error})"
                        except Exception as imp_err:
                            detail = f" (Import error: {imp_err})"
                        st.error(f"Supabase client is not configured correctly.{detail}")
            
            st.markdown("---")
            st.write(get_text("dont_have_account", lang))
            if st.button(get_text("create_new_account", lang), use_container_width=True):
                st.session_state.page = "register"

def register_page(lang, sign_up, get_supabase_client):
    # Center the form
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.title(get_text("title", lang))
        
        # Simple registration form in a container
        with st.container():
            st.subheader(get_text("create_account", lang))
            
            # Form fields with placeholders and help
            name = st.text_input(get_text("full_name", lang), placeholder=get_text("enter_full_name", lang))
            email = st.text_input(get_text("email_address", lang), placeholder=get_text("enter_email", lang))
            
            # Optional fields for user schema
            state_label = "State (Optional)" if lang == "en" else ("राज्य (वैकल्पिक)" if lang == "hi" else "राज्य (पर्यायी)")
            district_label = "District (Optional)" if lang == "en" else ("ज़िला (वैकल्पिक)" if lang == "hi" else "जिल्हा (पर्यायी)")
            state = st.text_input(state_label)
            district = st.text_input(district_label)
            
            password = st.text_input(get_text("password", lang), type="password", 
                                   placeholder=get_text("choose_password", lang),
                                   help=get_text("password_help", lang))
            
            if st.button(get_text("create_account", lang), use_container_width=True):
                if not name or not email or not password:
                    st.warning(get_text("fill_all_fields", lang))
                elif len(password) < 6:
                    st.warning(get_text("password_length_warn", lang))
                else:
                    if get_supabase_client is not None and sign_up is not None and get_supabase_client():
                        try:
                            resp = sign_up(email, password, name, state=state if state else None, district=district if district else None)
                            if resp and resp.get('user'):
                                st.success(get_text("acc_created_success", lang))
                                st.info(get_text("login_info", lang))
                                st.session_state.page = "login"
                            else:
                                st.error(get_text("could_not_create", lang))
                        except Exception as e:
                            st.error(f"{get_text('could_not_create', lang)}: {e}")
                    else:
                        detail = ""
                        try:
                            from database import supabase_client as _sc
                            if getattr(_sc, "last_client_error", None):
                                detail = f" ({_sc.last_client_error})"
                        except Exception as imp_err:
                            detail = f" (Import error: {imp_err})"
                        st.error(f"Supabase client is not configured correctly.{detail}")
            
            st.markdown("---")
            st.write(get_text("already_have_account", lang))
            if st.button(get_text("back_to_login", lang), use_container_width=True):
                st.session_state.page = "login"
