import os
from dotenv import load_dotenv
# Load .env using absolute path relative to this script
current_dir = os.path.dirname(os.path.abspath(__file__))
load_dotenv(dotenv_path=os.path.join(current_dir, ".env"), override=True)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 
import streamlit as st

# Sync Streamlit Cloud Secrets into os.environ (both top-level and nested sections)
try:
    for _k, _v in st.secrets.items():
        if isinstance(_v, str) and not os.getenv(_k):
            os.environ[_k] = _v.strip()
        elif hasattr(_v, "items"):
            for _sub_k, _sub_v in _v.items():
                if isinstance(_sub_v, str) and not os.getenv(_sub_k):
                    os.environ[_sub_k] = _sub_v.strip()
except Exception:
    pass
from translations import get_text
import numpy as np
import json
import sqlite3
import pandas as pd
import requests
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from ultralytics import YOLO

# Import views
from views.dashboard import dashboard_page
from views.auth import login_page, register_page
from views.sidebar import show_navigation
from views.disease import disease_detection_page
from views.recommendation import crop_recommendation_page
from views.pest import pest_detection_page
from views.history import history_page
from views.admin import admin_panel_page
from views.chatbot import chatbot_page

try:
    from database.supabase_client import (
        get_client as get_supabase_client,
        sign_up,
        sign_in,
        admin_sign_in,
        upload_image,
        insert_crop_disease_analysis,
        insert_pest_outbreak,
        insert_crop_recommendation,
        get_all_disease,
        get_all_pest,
        get_unvalidated_disease,
        get_unvalidated_pest,
        mark_validated,
        get_user_disease_history,
        get_user_pest_history
    )
except Exception as e:
    print(f"Failed to import database.supabase_client: {e}")
    get_supabase_client = None
    sign_up = None
    sign_in = None
    admin_sign_in = None
    upload_image = None
    insert_crop_disease_analysis = None
    insert_pest_outbreak = None
    insert_crop_recommendation = None
    get_all_disease = None
    get_all_pest = None
    get_unvalidated_disease = None
    get_unvalidated_pest = None
    mark_validated = None
    get_user_disease_history = None
    get_user_pest_history = None

import google.generativeai as genai
from datetime import datetime, timedelta

@st.cache_data(ttl=3600, show_spinner=False)
def get_gemini_response(prompt):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        try:
            api_key = st.secrets.get("GEMINI_API_KEY")
        except Exception:
            api_key = None
    if not api_key:
        raise ValueError("Gemini API key is not configured in .env or Streamlit Secrets.")
    
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-2.5-flash')
        response = model.generate_content(prompt)
        return response.text
    except Exception as e25:
        print(f"Gemini 2.5 Error: {e25}. Trying Gemini 1.5...")
        try:
            model = genai.GenerativeModel('gemini-1.5-flash')
            response = model.generate_content(prompt)
            return response.text
        except Exception as e15:
            print(f"Gemini 1.5 Error: {e15}")
            raise e15

# ==============================
# APP CONFIG
# ==============================
st.set_page_config(page_title="🌾 AI Crop Assistant", layout="wide")

def apply_custom_theme():
    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
        
        html, body, [class*="css"]  {
            font-family: 'Inter', sans-serif !important;
        }
        
        /* Modern gradients for buttons */
        .stButton > button {
            background: linear-gradient(135deg, #00e676, #1de9b6);
            color: #121212 !important;
            border-radius: 8px;
            border: none;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
            transition: all 0.3s ease;
            font-weight: 600;
        }
        .stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 12px rgba(0, 230, 118, 0.4);
            color: #000 !important;
            border: none;
        }
        
        /* Keep sidebar toggle visible while hiding menu/deploy buttons and footer */
        header {
            background: transparent !important;
        }
        #MainMenu, .stDeployButton, footer {
            visibility: hidden;
            display: none;
        }
        
        /* Ensure the sidebar toggle icon stays visible and styled */
        [data-testid="stSidebarCollapseButton"],
        [data-testid="collapsedControl"] {
            visibility: visible !important;
            display: flex !important;
            color: #00e676 !important;
            z-index: 999999 !important;
        }
        
        /* Glassmorphism for sidebar */
        [data-testid="stSidebar"] {
            background-color: rgba(28, 31, 38, 0.7) !important;
            backdrop-filter: blur(10px);
        }
        
        /* Input styling */
        .stTextInput > div > div > input, .stNumberInput > div > div > input {
            border-radius: 8px;
        }
        </style>
    """, unsafe_allow_html=True)

apply_custom_theme()

# ==============================
# LANGUAGE CONFIGURATION
# ==============================
if "language" not in st.session_state:
    st.session_state.language = "en"

lang_map = {
    "English": "en",
    "हिन्दी (Hindi)": "hi",
    "मराठी (Marathi)": "mr"
}
default_idx = list(lang_map.values()).index(st.session_state.language) if st.session_state.language in lang_map.values() else 0
selected_lang = st.sidebar.selectbox("🌐 Language / भाषा", list(lang_map.keys()), index=default_idx)
st.session_state.language = lang_map[selected_lang]
lang = st.session_state.language

MODEL_DISEASE_PATH = os.path.join(current_dir, "models", "plant_village_model_20260511_204122.pth")
MODEL_CROP_PATH = os.path.join(current_dir, "models", "crop_model.pkl")
INDICES_PATH = os.path.join(current_dir, "models", "class_indices_20260511_204122.json")
UPLOAD_FOLDER = os.path.join(current_dir, "static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

DISEASE_GUIDE_PATH = os.path.join(current_dir, "Copy of disease_management_and_cultivation_guide.txt")
CROP_GUIDE_PATH = os.path.join(current_dir, "cultivation_guide_22_crops.txt")

# Helper to normalize string for disease matching
def normalize_str(s):
    return "".join(c for c in s.lower() if c.isalnum())

# Parser for disease guide
def parse_disease_guide(file_path):
    if not os.path.exists(file_path):
        return {}
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
    except Exception:
        return {}
        
    disease_map = {}
    current_crop_names = []
    current_disease_name = None
    current_tips = []
    current_fert = []
    current_mode = None
    
    for line in lines:
        line_str = line.strip()
        if not line_str:
            continue
            
        if line_str.startswith("## ") and not line_str.startswith("### "):
            if current_crop_names and current_disease_name:
                for cn in current_crop_names:
                    disease_map[(cn, current_disease_name.lower())] = {
                        "tips": "\n".join(f"- {t}" for t in current_tips),
                        "fertilizer": "\n".join(f"- {f}" for f in current_fert)
                    }
                current_disease_name = None
                current_tips = []
                current_fert = []
                current_mode = None
                
            crop_part = line_str[3:]
            for emoji in ["🍎", "🫑", "🍒", "🌽", "🍇", "🍑", "🥔", "🍓", "🍅"]:
                crop_part = crop_part.replace(emoji, "")
            crop_part = crop_part.split("(")[0].strip()
            current_crop_names = [c.strip().lower() for c in crop_part.split("/")]
            
        elif line_str.startswith("### "):
            if current_crop_names and current_disease_name:
                for cn in current_crop_names:
                    disease_map[(cn, current_disease_name.lower())] = {
                        "tips": "\n".join(f"- {t}" for t in current_tips),
                        "fertilizer": "\n".join(f"- {f}" for f in current_fert)
                    }
                current_tips = []
                current_fert = []
                current_mode = None
                
            disease_part = line_str[4:]
            current_disease_name = disease_part.split("(")[0].strip()
            
        elif current_disease_name:
            if line_str.startswith("Cultivation Tips:") or line_str.startswith("* Cultivation Tips:"):
                current_mode = "tips"
                parts = line_str.split(":", 1)
                content_str = parts[1].strip() if len(parts) > 1 else ""
                if content_str:
                    current_tips.append(content_str)
            elif line_str.startswith("Fertilizer Recommendation:") or line_str.startswith("* Fertilizer Recommendation:"):
                current_mode = "fert"
                parts = line_str.split(":", 1)
                content_str = parts[1].strip() if len(parts) > 1 else ""
                if content_str:
                    current_fert.append(content_str)
            elif line_str.startswith("*") or line_str.startswith("-"):
                content_str = line_str.lstrip("*- ").strip()
                if current_mode == "tips":
                    current_tips.append(content_str)
                elif current_mode == "fert":
                    current_fert.append(content_str)
                    
    if current_crop_names and current_disease_name:
        for cn in current_crop_names:
            disease_map[(cn, current_disease_name.lower())] = {
                "tips": "\n".join(f"- {t}" for t in current_tips),
                "fertilizer": "\n".join(f"- {f}" for f in current_fert)
            }
            
    return disease_map

# Parser for crop guide
def parse_crop_guide(file_path):
    if not os.path.exists(file_path):
        return {}
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
    except Exception:
        return {}
        
    crop_map = {}
    current_crop = None
    current_tips = []
    current_fert = []
    current_mode = None
    
    for line in lines:
        line_str = line.strip()
        if not line_str:
            continue
            
        if line_str.startswith("### "):
            if current_crop:
                crop_map[current_crop] = {
                    "tips": "\n".join(f"- {t}" for t in current_tips),
                    "fertilizer": "\n".join(f"- {f}" for f in current_fert)
                }
                current_tips = []
                current_fert = []
                current_mode = None
                
            crop_name = line_str[4:].split("(")[0].strip().lower()
            current_crop = crop_name
            
        elif current_crop:
            if "**Cultivation Tips:**" in line_str or "Cultivation Tips:" in line_str:
                current_mode = "tips"
                parts = line_str.split(":", 1)
                content_str = parts[1].strip() if len(parts) > 1 else ""
                content_str = content_str.lstrip("*- ").strip()
                if content_str:
                    current_tips.append(content_str)
            elif "**Fertilizer Recommendation:**" in line_str or "Fertilizer Recommendation:" in line_str:
                current_mode = "fert"
                parts = line_str.split(":", 1)
                content_str = parts[1].strip() if len(parts) > 1 else ""
                content_str = content_str.lstrip("*- ").strip()
                if content_str:
                    current_fert.append(content_str)
            elif line_str.startswith("*") or line_str.startswith("-"):
                content_str = line_str.lstrip("*- ").strip()
                if current_mode == "tips":
                    current_tips.append(content_str)
                elif current_mode == "fert":
                    current_fert.append(content_str)
            elif line_str.startswith("##") and not line_str.startswith("### "):
                if current_crop:
                    crop_map[current_crop] = {
                        "tips": "\n".join(f"- {t}" for t in current_tips),
                        "fertilizer": "\n".join(f"- {f}" for f in current_fert)
                    }
                    current_crop = None
                    current_tips = []
                    current_fert = []
                    current_mode = None
                    
    if current_crop:
        crop_map[current_crop] = {
            "tips": "\n".join(f"- {t}" for t in current_tips),
            "fertilizer": "\n".join(f"- {f}" for f in current_fert)
        }
        
    return crop_map

STATIC_DISEASE_MAP = parse_disease_guide(DISEASE_GUIDE_PATH)
STATIC_CROP_MAP = parse_crop_guide(CROP_GUIDE_PATH)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==============================
# LOAD MODELS
# ==============================
@st.cache_resource
def load_crop_model():
    try:
        try:
            import joblib
        except Exception:
            st.sidebar.error("❌ Python package 'joblib' is not installed. Install it with `pip install joblib` and redeploy the app.")
            return None
        if not os.path.exists(MODEL_CROP_PATH):
            st.sidebar.error(f"❌ Crop model file not found at {MODEL_CROP_PATH}")
            return None
        model = joblib.load(MODEL_CROP_PATH)
        st.sidebar.success("✅ Crop model loaded successfully!")
        return model
    except Exception as e:
        st.sidebar.error(f"❌ Error loading crop model: {e}")
        return None

@st.cache_resource
def load_disease_model():
    try:
        if not os.path.exists(MODEL_DISEASE_PATH):
            st.sidebar.error(f"❌ Disease model file not found at {MODEL_DISEASE_PATH}")
            return None, None
        if not os.path.exists(INDICES_PATH):
            st.sidebar.error(f"❌ Disease class indices file not found at {INDICES_PATH}")
            return None, None
            
        with open(INDICES_PATH, "r") as f:
            class_to_idx = json.load(f)
        idx_to_class = {v: k for k, v in class_to_idx.items()}
        num_classes = len(idx_to_class)

        weights = models.EfficientNet_B3_Weights.DEFAULT
        model = models.efficientnet_b3(weights=weights)
        in_features = model.classifier[1].in_features
        
        # Must match the architecture from train_plant_village_model.py
        model.classifier = nn.Sequential(
            nn.BatchNorm1d(in_features),
            nn.Dropout(p=0.5),
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Dropout(p=0.4),
            nn.Linear(512, num_classes)
        )
        
        model.load_state_dict(torch.load(MODEL_DISEASE_PATH, map_location=device))
        model = model.to(device)
        model.eval()
        
        st.sidebar.success("✅ Disease model loaded successfully!")
        return model, idx_to_class
    except Exception as e:
        st.sidebar.error(f"❌ Error loading disease model: {e}")
        return None, None

# Load models at startup
disease_model, idx_to_class = load_disease_model()
crop_model = load_crop_model()

# ==============================
# AUTHENTICATION STATE
# ==============================
if "user" not in st.session_state:
    st.session_state.user = None

if "page" not in st.session_state:
    st.session_state.page = "login"

def logout():
    st.session_state.user = None
    st.session_state.page = "login"
    st.success(get_text("logout_success", lang))

# ==============================
# PAGE ROUTING
# ==============================
def show_navigation_wrapper():
    show_navigation(lang, logout)

if st.session_state.user:
    if st.session_state.page == "dashboard":
        dashboard_page(lang, show_navigation_wrapper)
    elif st.session_state.page == "disease_detection":
        disease_detection_page(
            lang, show_navigation_wrapper, disease_model, idx_to_class, device, 
            UPLOAD_FOLDER, get_gemini_response, STATIC_DISEASE_MAP, normalize_str,
            insert_crop_disease_analysis, upload_image, get_supabase_client
        )
    elif st.session_state.page == "pest_detection":
        pest_detection_page(
            lang, show_navigation_wrapper, current_dir, insert_pest_outbreak, 
            upload_image, get_supabase_client
        )
    elif st.session_state.page == "crop_recommendation":
        crop_recommendation_page(
            lang, show_navigation_wrapper, crop_model, get_gemini_response, 
            STATIC_CROP_MAP, insert_crop_recommendation, get_supabase_client
        )
    elif st.session_state.page == "farmbot":
        chatbot_page(lang, show_navigation_wrapper)
    elif st.session_state.page == "history":
        history_page(lang, show_navigation_wrapper, get_user_disease_history, get_user_pest_history)
    elif st.session_state.page == "admin_panel":
        admin_panel_page(show_navigation_wrapper, get_unvalidated_disease, get_unvalidated_pest, mark_validated)
    else:
        dashboard_page(lang, show_navigation_wrapper)
else:
    if st.session_state.page == "login":
        login_page(lang, sign_in, admin_sign_in, get_supabase_client)
    elif st.session_state.page == "register":
        register_page(lang, sign_up, get_supabase_client)