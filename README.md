# 🌾 AI Crop Assistant

AI Crop Assistant is a multilingual precision agriculture web platform built with Streamlit, Deep Learning, Computer Vision, and Generative AI to help farmers, agronomists, and administrators detect plant diseases, monitor pest outbreaks, recommend suitable crops, plan soil fertilization, and get real-time voice-enabled farming advice.

---

## ✨ Key Features

1. **🧪 Plant Disease Detection (`views/disease.py`)**
   - Uses a PyTorch **EfficientNet-B3** classifier (`models/plant_village_model_20260511_204122.pth`) trained on 29 PlantVillage crop-disease/healthy classes (30 index entries in `models/class_indices_20260511_204122.json`).
   - Computes confidence scores and severity levels (`Low`, `Medium`, `High`).
   - Generates tailored treatment recommendations via **Google Gemini** (`gemini-2.5-flash` / `gemini-1.5-flash`) with automatic fallback to a curated static guide (`Copy of disease_management_and_cultivation_guide.txt`).
   - Uploads scanned images and logs predictions to Supabase.

2. **🐞 Pest Detection & Outbreak Monitoring (`views/pest.py`)**
   - Uses a **YOLOv8n** object detection model (`models/pest_detection_Models/pest_detection_yolo_model1/weights/best.pt`) via `ultralytics` to detect and count pests with annotated bounding boxes.
   - Evaluates detections against a configurable **Pest Outbreak Threshold** and flags outbreaks automatically.
   - Syncs detection counts, breakdowns, and annotated scans to Supabase.

3. **🌱 Crop Recommendation & Fertilizer Strategy (`views/recommendation.py`)**
   - Uses a Scikit-Learn **Soft Voting Ensemble** (`VotingClassifier` combining `RandomForestClassifier`, `LogisticRegression`, and `DecisionTreeClassifier` in `models/crop_model.pkl`) across 22 crops using soil NPK, pH, temperature, humidity, and rainfall.
   - Supports city-based climate autofill (40-day historical temperature, humidity, and rainfall) via the **Open-Meteo** Geocoding & Archive APIs.
   - Generates crop cultivation & fertilizer guidance using Gemini AI (with static fallback from `cultivation_guide_22_crops.txt`) plus a rule-based NPK fertilizer gap analyzer.

4. **🤖 FarmBot — Multilingual Voice & Chat Advisor (`chatBot/farmBot.py`, `views/chatbot.py`)**
   - Conversational agriculture assistant powered by **LangChain + Google Gemini** (`ChatGoogleGenerativeAI` with `gemini-flash-lite-latest`) with sliding-window chat history.
   - Supports **Voice Input (Speech-to-Text)** via `streamlit-mic-recorder` and **Audio Readout (Text-to-Speech)** via `gTTS` (with a browser Web Speech API fallback).
   - Responds in English, Hindi (हिन्दी), Marathi (मराठी), and Hinglish.

5. **🌐 Multilingual Interface (`translations.py`)**
   - Switch dynamically between **English**, **हिन्दी (Hindi)**, and **मराठी (Marathi)** from the sidebar.

6. **📊 Analytics Dashboard, Scan History & Admin Panel (`views/dashboard.py`, `views/history.py`, `views/admin.py`)**
   - **Global Analytics Dashboard:** District-level disease and pest outbreak metrics, bar charts, and summary tables.
   - **User Scan History:** Personal log of past disease and pest scans with validation status.
   - **Admin Validation Panel:** Role-based review queue allowing admins to inspect uploaded images and mark disease/pest records as validated with notes.

7. **⚡ FastAPI Backend API (`backend_api/main.py`)**
   - Exposes `/api/predict/disease` and `/api/predict/pest` REST endpoints with CORS enabled for mobile/external clients (e.g., Expo).

---

## 🛠️ Tech Stack

- **Frontend:** Streamlit (`app.py`, `views/`), Custom Dark Glassmorphism CSS (`.streamlit/config.toml`)
- **Backend API:** FastAPI (`backend_api/main.py`)
- **Machine Learning & Computer Vision:**
  - PyTorch & Torchvision (`EfficientNet-B3` for leaf disease classification)
  - Ultralytics `YOLOv8` (pest object detection)
  - Scikit-Learn (`VotingClassifier` for crop recommendation)
- **Generative AI & Voice:** Google Gemini (`google-generativeai`, `langchain-google-genai`), `streamlit-mic-recorder`, `gTTS`
- **Database & Storage:** Supabase (Auth, PostgreSQL, Storage bucket `images` defined in `supabase_schema.sql`)
- **Weather & Geocoding API:** Open-Meteo

---

## 📊 Model Performance (Training & Testing Scores)

### 1. Production Models

| Task | Model & Artifact | Training Metrics | Testing / Validation Metrics | Source |
| :--- | :--- | :--- | :--- | :--- |
| **Plant Disease Detection** | PyTorch `EfficientNet-B3` (`models/plant_village_model_20260511_204122.pth`) | ~97.6% Train Accuracy, ~1.04 Train Loss (8 epochs, 80/20 UUID split) | **99% Accuracy** (0.99 weighted P/R/F1; 0.96 macro P / 0.99 macro R / 0.97 macro F1; `n = 13,192`) | [`evaluation_report_20260511_204122.txt`](plots/plant%20village%20detection%20plots/evaluation_report_20260511_204122.txt), [`accuracy_curve_20260511_204122.png`](plots/plant%20village%20detection%20plots/accuracy_curve_20260511_204122.png) |
| **Crop Recommendation** | Soft Voting Ensemble (`RF + LR + DT`, `models/crop_model.pkl`) | **99.32% Train Accuracy** (80/20 split, 22 crops) | **98.86% Test Accuracy** (0.99 macro & weighted P/R/F1; `n = 440`) | [`accuracy4.png`](reports/reports%202/accuracy4.png), [`classification_report4.txt`](reports/reports%202/classification_report4.txt) |
| **Pest Detection** | `YOLOv8n` (`models/pest_detection_Models/pest_detection_yolo_model1/weights/best.pt`) | Epoch 50 Train Loss: `box=2.0941`, `cls=0.9332`, `dfl=0.8009` | **Peak (Epoch 41):** `mAP@50 = 81.36%`, `mAP@50-95 = 34.46%`, `P = 77.94%`, `R = 80.81%` <br>**Final (Epoch 50):** `mAP@50 = 79.67%`, `mAP@50-95 = 34.08%`, `P = 77.78%`, `R = 80.91%`, Val Loss `box=2.0524`, `cls=1.0216` | Local training logs: `results.csv`, `results.png` (50 epochs, `yolov8n.pt`) |

### 2. Extended Crop Benchmark (40-Crop Dataset, `n = 3,616` Test Samples)

Comparative evaluation from [`research report/run_20260516_134501/model_comparison.csv`](research%20report/run_20260516_134501/model_comparison.csv):

| Model | Test Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest** | **93.61%** | 0.9368 | 0.9361 | 0.9363 |
| **Naive Bayes** | 93.36% | 0.8908 | 0.9336 | 0.9077 |
| **Decision Tree** | 93.34% | 0.9377 | 0.9334 | 0.9347 |
| **KNN** | 92.23% | 0.9229 | 0.9223 | 0.9220 |
| **Logistic Regression** | 89.57% | 0.8517 | 0.8957 | 0.8691 |
| **SVM** | 62.39% | 0.5172 | 0.6239 | 0.5310 |

---

## 📁 Directory Structure

```text
Ai-crop-assistant/
├── app.py                                           # Main Streamlit entrypoint & router
├── translations.py                                  # English, Hindi, Marathi UI strings
├── requirements.txt                                 # Python dependencies
├── supabase_schema.sql                              # PostgreSQL tables, indexes & storage policies
├── cultivation_guide_22_crops.txt                   # Static cultivation & fertilizer fallback guide
├── Copy of disease_management_and_cultivation_guide.txt # Static disease fallback guide
├── backend_api/
│   └── main.py                                      # FastAPI inference endpoints
├── chatBot/
│   └── farmBot.py                                   # LangChain + Gemini conversational chain
├── database/
│   ├── supabase_client.py                           # Supabase Auth, Storage & DB queries
│   └── firebase_client.py                           # Legacy Firebase client
├── views/
│   ├── auth.py                                      # Login & registration pages
│   ├── sidebar.py                                   # Role-aware sidebar navigation
│   ├── dashboard.py                                 # District-level analytics dashboard
│   ├── disease.py                                   # Leaf disease detection page
│   ├── pest.py                                      # Pest detection & outbreak page
│   ├── recommendation.py                            # Crop & fertilizer recommendation page
│   ├── chatbot.py                                   # FarmBot UI with STT/TTS
│   ├── history.py                                   # User scan history page
│   └── admin.py                                     # Admin validation panel
├── models/                                          # Trained production weights & class indices
│   ├── plant_village_model_20260511_204122.pth
│   ├── class_indices_20260511_204122.json
│   ├── crop_model.pkl
│   └── pest_detection_Models/pest_detection_yolo_model1/weights/best.pt
├── data/                                            # Training datasets & JSON tip dictionaries
├── model_training/                                  # Model training & evaluation scripts
├── plots/                                           # Training curves & confusion matrices
├── reports/                                         # Classification reports
├── research report/                                 # Comparative model evaluation outputs
└── scripts/                                         # Data prep & evaluation utilities
```

---

## 🚀 Getting Started

### Prerequisites
- Python 3.10+
- `pip`
- A [Supabase](https://supabase.com/) project (with `supabase_schema.sql` executed in the SQL Editor)
- A [Google Gemini API Key](https://aistudio.google.com/)

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/shaikhjahir750/Ai-crop-assistant.git
   cd Ai-crop-assistant
   ```

2. **Create a virtual environment (recommended) and install dependencies:**
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS/Linux:
   source venv/bin/activate

   pip install -r requirements.txt
   ```
   > **Note:** If you also run the FastAPI service in `backend_api/main.py` or `app.py`'s direct Gemini SDK integration, ensure `google-generativeai`, `fastapi`, `uvicorn`, and `python-multipart` are installed in your environment.

3. **Configure Supabase:**
   - Open your Supabase project's **SQL Editor** and run [`supabase_schema.sql`](supabase_schema.sql) to create the `users`, `system_admins`, `crop_disease_analysis`, `pest_detection_outbreak`, and `crop_recommendations` tables along with the public `images` storage bucket and policies.

4. **Environment Setup:**
   Create a `.env` file in the root directory (never commit `.env` to GitHub):
   ```env
   SUPABASE_URL=your_supabase_project_url
   SUPABASE_KEY=your_supabase_anon_or_service_key
   GEMINI_API_KEY=your_google_gemini_api_key
   GEMINI_API_KEY2=your_optional_secondary_gemini_key_for_farmbot
   ```

5. **Run the Streamlit Application:**
   ```bash
   streamlit run app.py
   ```

6. **(Optional) Run the FastAPI Inference Server:**
   ```bash
   uvicorn backend_api.main:app --reload --port 8000
   ```
