import os
import json
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
import io
import numpy as np

app = FastAPI(title="AI Crop Assistant API")

# Allow CORS for Expo
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Paths and device
current_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DISEASE_PATH = os.path.join(current_dir, "models", "plant_village_model_20260511_204122.pth")
INDICES_PATH = os.path.join(current_dir, "models", "class_indices_20260511_204122.json")
MODEL_CROP_PATH = os.path.join(current_dir, "models", "crop_model.pkl")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Global models
disease_model = None
idx_to_class = {}
pest_model = None

def load_disease_model():
    global disease_model, idx_to_class
    if not os.path.exists(MODEL_DISEASE_PATH) or not os.path.exists(INDICES_PATH):
        print("Disease model files not found.")
        return
        
    with open(INDICES_PATH, "r") as f:
        class_to_idx = json.load(f)
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    num_classes = len(idx_to_class)

    weights = models.EfficientNet_B3_Weights.DEFAULT
    model = models.efficientnet_b3(weights=weights)
    in_features = model.classifier[1].in_features
    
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
    disease_model = model
    print("Disease model loaded.")

def load_pest_model():
    global pest_model
    pest_model_path = os.path.join(current_dir, "models", "best.pt")
    if os.path.exists(pest_model_path):
        pest_model = YOLO(pest_model_path)
        print("Pest model loaded.")
    else:
        print("Pest model not found.")

@app.on_event("startup")
def startup_event():
    load_disease_model()
    load_pest_model()

@app.get("/")
def read_root():
    return {"message": "AI Crop Assistant API is running"}

@app.post("/api/predict/disease")
async def predict_disease(file: UploadFile = File(...)):
    if disease_model is None:
        raise HTTPException(status_code=500, detail="Disease model is not loaded.")
    
    try:
        contents = await file.read()
        img = Image.open(io.BytesIO(contents)).convert('RGB')
        
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        img_tensor = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = disease_model(img_tensor)
            probs = torch.nn.functional.softmax(outputs, dim=1)[0].cpu().numpy()

        top_idx = int(np.argmax(probs))
        label = idx_to_class[top_idx]
        confidence = float(probs[top_idx])

        return {
            "label": label,
            "confidence": confidence
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/predict/pest")
async def predict_pest(file: UploadFile = File(...)):
    if pest_model is None:
        raise HTTPException(status_code=500, detail="Pest model is not loaded.")
        
    try:
        contents = await file.read()
        img = Image.open(io.BytesIO(contents)).convert('RGB')
        
        # Save temp image for YOLO (it prefers paths for prediction sometimes, but numpy array works too)
        img_cv = np.array(img)
        img_cv = img_cv[:, :, ::-1].copy() # RGB to BGR
        
        results = pest_model(img_cv)
        
        boxes = []
        highest_conf = 0.0
        
        if len(results) > 0:
            result = results[0]
            if len(result.boxes) > 0:
                for box in result.boxes:
                    conf = float(box.conf[0].cpu().numpy())
                    cls = int(box.cls[0].cpu().numpy())
                    name = result.names[cls]
                    boxes.append({
                        "name": name,
                        "confidence": conf
                    })
                    if conf > highest_conf:
                        highest_conf = conf

        # Usually if boxes list is empty, no pests detected
        outbreak = len(boxes) > 2
        
        return {
            "boxes": boxes,
            "highest_confidence": highest_conf,
            "outbreak": outbreak
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
