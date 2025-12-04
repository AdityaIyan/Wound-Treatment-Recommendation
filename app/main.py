# main.py — Keras .h5 (EfficientNet), display 640x640, prediksi 224x224, preprocess_input
import os
import io
import base64
import numpy as np
from PIL import Image, ImageOps
from pydantic import BaseModel
from typing import Any, Dict
from rule_engine import apply_rules

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.efficientnet import preprocess_input

MODEL_PATH = "model/model_efficientnetB1.h5"
DISPLAY_SIZE = (640, 640)
MODEL_INPUT_SIZE = (224, 224)
CLASS_NAMES = [
    "Abrasions", "Bruises", "Burns",
    "Cut", "Diabetic Wounds", "Laseration",
    "Normal", "Pressure Wounds", "Surgical Wounds",
    "Venous Wounds"
]

# FASTAPI SETUP
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
class RecommendRequest(BaseModel):
    predicted_label: str
    confidence: float
    answers: Dict[str, Any]

def pil_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")

def preprocess_bytes(image_bytes: bytes):

    # Baca gambar asli
    img = Image.open(io.BytesIO(image_bytes))
    img = ImageOps.exif_transpose(img).convert("RGB")

    # Fit proporsional ke 640x640 untuk tampilan
    img_display = ImageOps.fit(img, DISPLAY_SIZE, Image.Resampling.LANCZOS)

    # Siapkan array untuk model (224x224)
    img_for_model = img_display.resize(MODEL_INPUT_SIZE, Image.Resampling.LANCZOS)
    arr = np.expand_dims(np.array(img_for_model, dtype=np.float32), axis=0)
    arr = preprocess_input(arr)  # sama persis seperti notebook

    return img_display, arr

if not os.path.isfile(MODEL_PATH):
    raise RuntimeError(f"Model H5 tidak ditemukan: {os.path.abspath(MODEL_PATH)}")

model = load_model(MODEL_PATH) 
NUM_CLASSES = len(CLASS_NAMES)

# ENDPOINTS
@app.get("/health")
def health():
    return {
        "cwd": os.getcwd(),
        "model": os.path.abspath(MODEL_PATH),
        "display_size": DISPLAY_SIZE,
        "model_input_size": MODEL_INPUT_SIZE,
        "num_classes": NUM_CLASSES,
        "first_labels": CLASS_NAMES[:5],
        "tf_version": tf.__version__,
    }

@app.get("/")
def root():
    return {"message": "Wound classifier API (.h5) — display 640x640, predict 224x224"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        image_bytes = await file.read()

        # Preprocess (display 640x640, predict 224x224 + preprocess_input)
        img_display, x = preprocess_bytes(image_bytes)

        # Prediksi
        probs = model.predict(x)[0]  
        top_idx = int(np.argmax(probs))
        conf = float(probs[top_idx])
        label = CLASS_NAMES[top_idx]

        return {
            "image_640": pil_to_b64(img_display), 
            "predicted_label": label,
            "confidence": conf
        }

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.post("/recommend")
def recommend(req: RecommendRequest):
    """
    Endpoint ini menerima hasil prediksi + jawaban user dari frontend,
    lalu memanggil rule_engine.apply_rules untuk dapat rekomendasi.
    """
    result = apply_rules(req.predicted_label, req.answers)
    # kamu bisa juga ikut kirim balik confidence kalau mau
    result["predicted_label"] = req.predicted_label
    result["confidence"] = req.confidence
    return result
