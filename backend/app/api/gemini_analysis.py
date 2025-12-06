"""
API endpoints for Gemini-powered phishing analysis.
"""
from fastapi import APIRouter, Request, HTTPException, UploadFile, File, Form
from pydantic import BaseModel
from typing import Optional
import time


router = APIRouter()


class URLAnalysisRequest(BaseModel):
    url: str
    context: Optional[str] = None


class EmailAnalysisRequest(BaseModel):
    subject: str
    body: str
    sender: Optional[str] = None


class TrainingRequest(BaseModel):
    scenario_type: str = "general"


class ThreatExplanationRequest(BaseModel):
    threat_description: str


@router.post("/gemini/analyze-url")
async def analyze_url_with_gemini(req: URLAnalysisRequest, request: Request):
    """
    Analyze URL using Gemini 3 Pro's advanced reasoning capabilities.
    
    This endpoint leverages Gemini's multimodal AI to provide:
    - Deep reasoning about phishing indicators
    - Contextual analysis of URL structure
    - Detailed risk assessment with explanations
    """
    try:
        gemini_client = request.app.state.gemini_client
        if not gemini_client or not gemini_client.is_initialized():
            raise HTTPException(status_code=503, detail="Gemini API not initialized")
        
        start_time = time.time()
        result = await gemini_client.analyze_url_with_reasoning(req.url, req.context)
        processing_time = time.time() - start_time
        
        return {
            "success": True,
            "analysis": result,
            "meta": {
                "processing_time_ms": round(processing_time * 1000, 2),
                "model": "gemini-3-pro",
                "timestamp": int(time.time())
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@router.post("/gemini/analyze-email")
async def analyze_email_with_gemini(req: EmailAnalysisRequest, request: Request):
    """
    Analyze email content using Gemini's advanced natural language understanding.
    
    Features:
    - Detection of social engineering tactics
    - Sentiment and urgency analysis
    - Impersonation detection
    - Actionable recommendations
    """
    try:
        gemini_client = request.app.state.gemini_client
        if not gemini_client or not gemini_client.is_initialized():
            raise HTTPException(status_code=503, detail="Gemini API not initialized")
        
        start_time = time.time()
        result = await gemini_client.analyze_email_content(
            req.subject, 
            req.body, 
            req.sender
        )
        processing_time = time.time() - start_time
        
        return {
            "success": True,
            "analysis": result,
            "meta": {
                "processing_time_ms": round(processing_time * 1000, 2),
                "model": "gemini-3-pro",
                "timestamp": int(time.time())
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@router.post("/gemini/analyze-screenshot")
async def analyze_screenshot_with_gemini(
    request: Request,
    file: UploadFile = File(...),
    url: Optional[str] = Form(None)
):
    """
    Analyze website screenshot using Gemini's vision capabilities.
    
    Multimodal analysis includes:
    - Visual brand impersonation detection
    - UI/UX security red flags
    - Design quality assessment
    - Trust indicator verification
    """
    try:
        gemini_client = request.app.state.gemini_client
        if not gemini_client or not gemini_client.is_initialized():
            raise HTTPException(status_code=503, detail="Gemini API not initialized")
        
        # Validate file type
        if not file.content_type or not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        # Read image bytes
        image_bytes = await file.read()
        
        start_time = time.time()
        result = await gemini_client.analyze_screenshot(image_bytes, url)
        processing_time = time.time() - start_time
        
        return {
            "success": True,
            "analysis": result,
            "meta": {
                "processing_time_ms": round(processing_time * 1000, 2),
                "model": "gemini-3-pro-vision",
                "timestamp": int(time.time())
            }
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@router.post("/gemini/generate-training")
async def generate_security_training(req: TrainingRequest, request: Request):
    """
    Generate personalized security awareness training using Gemini.
    
    Creates:
    - Interactive learning modules
    - Real-world scenarios
    - Knowledge checks and quizzes
    - Actionable best practices
    """
    try:
        gemini_client = request.app.state.gemini_client
        if not gemini_client or not gemini_client.is_initialized():
            raise HTTPException(status_code=503, detail="Gemini API not initialized")
        
        start_time = time.time()
        result = await gemini_client.generate_security_training(req.scenario_type)
        processing_time = time.time() - start_time
        
        return {
            "success": True,
            "training": result,
            "meta": {
                "processing_time_ms": round(processing_time * 1000, 2),
                "model": "gemini-3-pro",
                "timestamp": int(time.time())
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Training generation failed: {str(e)}")


@router.post("/gemini/explain-threat")
async def explain_threat(req: ThreatExplanationRequest, request: Request):
    """
    Get plain-language explanation of security threats using Gemini.
    
    Provides:
    - Simple, non-technical explanations
    - Step-by-step threat breakdown
    - Protection strategies
    - Real-world examples
    """
    try:
        gemini_client = request.app.state.gemini_client
        if not gemini_client or not gemini_client.is_initialized():
            raise HTTPException(status_code=503, detail="Gemini API not initialized")
        
        start_time = time.time()
        result = await gemini_client.explain_threat(req.threat_description)
        processing_time = time.time() - start_time
        
        return {
            "success": True,
            "explanation": result,
            "meta": {
                "processing_time_ms": round(processing_time * 1000, 2),
                "model": "gemini-3-pro",
                "timestamp": int(time.time())
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Explanation failed: {str(e)}")


@router.get("/gemini/status")
async def gemini_status(request: Request):
    """
    Check Gemini API status and capabilities.
    """
    try:
        gemini_client = request.app.state.gemini_client
        is_ready = gemini_client and gemini_client.is_initialized()
        
        return {
            "status": "ready" if is_ready else "unavailable",
            "capabilities": [
                "url_analysis",
                "email_analysis",
                "screenshot_analysis",
                "training_generation",
                "threat_explanation"
            ] if is_ready else [],
            "model": "gemini-3-pro" if is_ready else None,
            "multimodal": is_ready
        }
    except Exception as e:
        return {
            "status": "error",
            "error": str(e)
        }
