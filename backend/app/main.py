from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from .api import health, verdict, gemini_analysis
from .core.model_loader import ModelLoader
from .core.gemini_client import GeminiClient
import os

app = FastAPI(
    title="PhishGuard Pro - AI Security Platform",
    version="2.0.0",
    description="Advanced phishing detection powered by Gemini 3 Pro"
)

# CORS - allow all origins for hackathon/dev; recommend restricting in prod
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Attach routers
app.include_router(health.router, prefix="/api")
app.include_router(verdict.router, prefix="/api")
app.include_router(gemini_analysis.router, prefix="/api")

# Load model singleton
MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "..", "data", "models", "phish_model_v1.pkl")
MODEL_PATH = os.path.abspath(MODEL_PATH)
model_loader = ModelLoader(model_path=MODEL_PATH)

@app.on_event("startup")
def startup_event():
    # Load traditional ML model
    try:
        model_loader.load()
        app.state.model = model_loader
        print("[startup] ML model loaded successfully")
    except Exception as e:
        print(f"[startup] model load warning: {e}")
    
    # Initialize Gemini client
    try:
        gemini_client = GeminiClient()
        app.state.gemini_client = gemini_client
        print("[startup] Gemini API initialized successfully")
    except Exception as e:
        print(f"[startup] Gemini API warning: {e}")
        app.state.gemini_client = None

class RootResponse(BaseModel):
    status: str
    version: str
    features: list

@app.get("/", response_model=RootResponse)
def root():
    return {
        "status": "PhishGuard Pro backend running",
        "version": "2.0.0",
        "features": [
            "ml_detection",
            "gemini_analysis",
            "multimodal_vision",
            "security_training",
            "threat_explanation"
        ]
    }