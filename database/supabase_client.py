import os
from dotenv import load_dotenv
from supabase import create_client, Client

# Load environment variables
current_dir = os.path.dirname(os.path.abspath(__file__))
dotenv_path = os.path.join(current_dir, "..", ".env")
load_dotenv(dotenv_path=dotenv_path, override=True)

last_client_error: str | None = None


def _get_config_value(key: str) -> tuple[str | None, str]:
    key_lower = key.lower()
    for env_k, env_v in os.environ.items():
        if env_k.lower() == key_lower and env_v and env_v.strip():
            return env_v.strip(), "env"
    try:
        import streamlit as st
        secrets_dict = dict(st.secrets)
        for sec_k, sec_v in secrets_dict.items():
            if sec_k.lower() == key_lower and sec_v is not None and str(sec_v).strip():
                return str(sec_v).strip(), "secrets"
            if hasattr(sec_v, "items"):
                for sub_k, sub_v in sec_v.items():
                    if sub_k.lower() == key_lower and sub_v is not None and str(sub_v).strip():
                        return str(sub_v).strip(), "secrets"
        return None, f"st.secrets keys={list(secrets_dict.keys())}"
    except Exception as sec_err:
        return None, f"st.secrets error={type(sec_err).__name__}: {sec_err}"


def get_client() -> Client | None:
    global last_client_error
    supabase_url, url_diag = _get_config_value("SUPABASE_URL")
    supabase_key, key_diag = _get_config_value("SUPABASE_KEY")
    if not supabase_url or not supabase_key:
        missing = [k for k, v in [("SUPABASE_URL", supabase_url), ("SUPABASE_KEY", supabase_key)] if not v]
        diag = url_diag if not supabase_url else key_diag
        last_client_error = f"Missing environment/secret key(s): {', '.join(missing)} | {diag}"
        print(f"Supabase config warning: {last_client_error}")
        return None
    try:
        client = create_client(supabase_url, supabase_key)
        last_client_error = None
        return client
    except Exception as e:
        last_client_error = f"create_client failed: {e}"
        print(f"Supabase client error: {last_client_error}")
        return None

def sign_up(email: str, password: str, name: str, state: str = None, district: str = None):
    client = get_client()
    if client is None:
        raise RuntimeError("Supabase client not configured.")
    
    # Sign up via Supabase Auth
    # Supabase allows storing metadata
    auth_response = client.auth.sign_up({
        "email": email, 
        "password": password,
        "options": {
            "data": {
                "name": name
            }
        }
    })
    
    # If successful and a user is returned
    if auth_response and auth_response.user:
        user_id = auth_response.user.id
        # Also create a record in our public `users` table
        try:
            payload = {
                "id": user_id,
                "name": name,
                "email": email
            }
            if state:
                payload["state"] = state
            if district:
                payload["district"] = district
                
            client.table("users").insert(payload).execute()
        except Exception as e:
            print(f"Warning: Failed to insert public user record: {e}")
            
        return {
            "user": {
                "id": user_id,
                "email": email,
                "name": name
            }
        }
    return None

def sign_in(email: str, password: str):
    client = get_client()
    if client is None:
        raise RuntimeError("Supabase client not configured.")
    
    auth_response = client.auth.sign_in_with_password({"email": email, "password": password})
    
    if auth_response and auth_response.user:
        user_id = auth_response.user.id
        name = email
        # Attempt to fetch name from public users table
        try:
            res = client.table("users").select("name").eq("id", user_id).execute()
            if res.data and len(res.data) > 0:
                name = res.data[0].get("name", email)
            else:
                # Auto-heal: User exists in Auth but not in public.users (likely due to previous RLS issue)
                name = auth_response.user.user_metadata.get("name", email) if auth_response.user.user_metadata else email
                client.table("users").insert({
                    "id": user_id,
                    "name": name,
                    "email": email
                }).execute()
        except Exception as e:
            print(f"Warning: Failed to fetch/create public user record: {e}")
            
        # Check if user is an admin
        is_admin = False
        
        # Hardcoded fallback for the primary admin email in case of database RLS issues
        if email.lower().strip() == "shaikhjahir750@gmail.com":
            is_admin = True
            
        try:
            admin_res = client.table("system_admins").select("role").eq("user_id", user_id).execute()
            if admin_res.data and len(admin_res.data) > 0:
                is_admin = True
        except Exception as e:
            print(f"Warning: Failed to check admin status: {e}")
            
        return {
            "user": {
                "id": user_id,
                "email": email,
                "name": name,
                "is_admin": is_admin
            }
        }
    raise Exception("Invalid credentials or login failed.")

def admin_sign_in(email: str, password: str):
    client = get_client()
    if client is None:
        raise RuntimeError("Supabase client not configured.")
        
    try:
        # Check against the new email/password columns in system_admins
        res = client.table("system_admins").select("*").eq("email", email).eq("password", password).execute()
        if res.data and len(res.data) > 0:
            admin_obj = res.data[0]
            return {
                "user": {
                    "id": admin_obj.get("id"),
                    "email": admin_obj.get("email"),
                    "name": admin_obj.get("name", "Admin"),
                    "is_admin": True
                }
            }
    except Exception as e:
        print(f"Admin sign-in query failed: {e}")
        
    raise Exception("Invalid Admin credentials.")

def upload_image(file_path: str, filename: str) -> str | None:
    client = get_client()
    if client is None:
        return None
    
    bucket_name = "images"
    try:
        with open(file_path, 'rb') as f:
            client.storage.from_(bucket_name).upload(filename, f, {"upsert": "true"})
        # Get public URL
        url = client.storage.from_(bucket_name).get_public_url(filename)
        return url
    except Exception as e:
        print(f"Error uploading image: {e}")
        return None

def insert_crop_disease_analysis(payload: dict):
    client = get_client()
    if client is None:
        return None
    return client.table("crop_disease_analysis").insert(payload).execute()

def insert_pest_outbreak(payload: dict):
    client = get_client()
    if client is None:
        return None
    return client.table("pest_detection_outbreak").insert(payload).execute()

def insert_crop_recommendation(payload: dict):
    client = get_client()
    if client is None:
        return None
    return client.table("crop_recommendations").insert(payload).execute()

# --- Global & Admin Functions ---

def get_unvalidated_disease():
    client = get_client()
    if not client: return []
    res = client.table("crop_disease_analysis").select("*, users(name, district, state)").eq("is_validated", False).execute()
    return res.data

def get_unvalidated_pest():
    client = get_client()
    if not client: return []
    res = client.table("pest_detection_outbreak").select("*, users(name, district, state)").eq("is_validated", False).execute()
    return res.data

def get_all_disease():
    client = get_client()
    if not client: return []
    res = client.table("crop_disease_analysis").select("*, users(name, district)").eq("is_validated", True).execute()
    return res.data

def get_all_pest():
    client = get_client()
    if not client: return []
    res = client.table("pest_detection_outbreak").select("*, users(name, district)").eq("is_validated", True).execute()
    return res.data

def mark_validated(table_name, record_id, notes):
    client = get_client()
    if not client: return None
    res = client.table(table_name).update({"is_validated": True, "admin_notes": notes}).eq("id", record_id).execute()
    return res

def get_user_disease_history(user_id):
    client = get_client()
    if not client: return []
    res = client.table("crop_disease_analysis").select("*").eq("user_id", user_id).order("created_at", desc=True).execute()
    return res.data

def get_user_pest_history(user_id):
    client = get_client()
    if not client: return []
    res = client.table("pest_detection_outbreak").select("*").eq("user_id", user_id).order("created_at", desc=True).execute()
    return res.data
