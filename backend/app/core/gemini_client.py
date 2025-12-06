"""
Gemini 3 Pro API integration for advanced multimodal phishing analysis.
"""
import os
import json
import base64
from typing import Optional, Dict, Any, List
import google.generativeai as genai
from PIL import Image
import io


class GeminiClient:
    """Client for Gemini 3 Pro API with multimodal capabilities."""
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY environment variable not set")
        
        genai.configure(api_key=self.api_key)
        # Use Gemini 3 Pro by default
        self.model = genai.GenerativeModel('gemini-1.5-pro')
        self._initialized = True
    
    def is_initialized(self) -> bool:
        """Check if client is properly initialized."""
        return self._initialized and self.api_key is not None
    
    async def analyze_url_with_reasoning(self, url: str, context: Optional[str] = None) -> Dict[str, Any]:
        """
        Analyze URL using Gemini's advanced reasoning capabilities.
        
        Args:
            url: The URL to analyze
            context: Optional additional context about the URL
        
        Returns:
            Analysis results with reasoning, verdict, and confidence
        """
        prompt = f"""You are an expert cybersecurity analyst specializing in phishing detection.

Analyze this URL for phishing indicators:
URL: {url}

{f"Additional Context: {context}" if context else ""}

Provide a detailed analysis in the following JSON format:
{{
    "verdict": "phishing" or "legitimate" or "suspicious",
    "confidence": 0.0 to 1.0,
    "reasoning": "Detailed explanation of your analysis",
    "indicators": [
        {{"type": "domain", "description": "...", "severity": "high/medium/low"}},
        {{"type": "path", "description": "...", "severity": "high/medium/low"}},
        {{"type": "parameters", "description": "...", "severity": "high/medium/low"}}
    ],
    "recommendations": ["Action 1", "Action 2", ...],
    "risk_score": 0 to 100
}}

Focus on:
- Domain authenticity and typosquatting
- URL structure and suspicious patterns
- Known phishing techniques
- HTTPS usage
- Subdomain analysis
"""
        
        try:
            response = self.model.generate_content(prompt)
            # Parse JSON from response
            text = response.text.strip()
            # Remove markdown code blocks if present
            if text.startswith("```json"):
                text = text[7:]
            if text.startswith("```"):
                text = text[3:]
            if text.endswith("```"):
                text = text[:-3]
            
            result = json.loads(text.strip())
            return result
        except Exception as e:
            return {
                "verdict": "error",
                "confidence": 0.0,
                "reasoning": f"Analysis failed: {str(e)}",
                "indicators": [],
                "recommendations": ["Unable to analyze. Please try again."],
                "risk_score": 0
            }
    
    async def analyze_email_content(self, subject: str, body: str, sender: Optional[str] = None) -> Dict[str, Any]:
        """
        Analyze email content for phishing indicators using advanced reasoning.
        
        Args:
            subject: Email subject line
            body: Email body content
            sender: Optional sender email address
        
        Returns:
            Analysis results with detailed reasoning
        """
        prompt = f"""You are an expert in email security and phishing detection.

Analyze this email for phishing indicators:

Subject: {subject}
{f"Sender: {sender}" if sender else ""}

Body:
{body}

Provide a detailed analysis in JSON format:
{{
    "verdict": "phishing" or "legitimate" or "suspicious",
    "confidence": 0.0 to 1.0,
    "reasoning": "Detailed explanation",
    "phishing_tactics": [
        {{"tactic": "urgency", "evidence": "...", "severity": "high/medium/low"}},
        {{"tactic": "impersonation", "evidence": "...", "severity": "high/medium/low"}}
    ],
    "red_flags": ["Flag 1", "Flag 2", ...],
    "safe_indicators": ["Indicator 1", "Indicator 2", ...],
    "recommendations": ["Action 1", "Action 2", ...],
    "risk_score": 0 to 100
}}

Look for:
- Urgency and pressure tactics
- Impersonation attempts
- Grammar and spelling errors
- Suspicious links or attachments
- Request for sensitive information
- Generic greetings vs personalization
"""
        
        try:
            response = self.model.generate_content(prompt)
            text = response.text.strip()
            
            # Remove markdown code blocks if present
            if text.startswith("```json"):
                text = text[7:]
            if text.startswith("```"):
                text = text[3:]
            if text.endswith("```"):
                text = text[:-3]
            
            result = json.loads(text.strip())
            return result
        except Exception as e:
            return {
                "verdict": "error",
                "confidence": 0.0,
                "reasoning": f"Analysis failed: {str(e)}",
                "phishing_tactics": [],
                "red_flags": [],
                "safe_indicators": [],
                "recommendations": ["Unable to analyze. Please try again."],
                "risk_score": 0
            }
    
    async def analyze_screenshot(self, image_bytes: bytes, url: Optional[str] = None) -> Dict[str, Any]:
        """
        Analyze screenshot using Gemini's vision capabilities.
        
        Args:
            image_bytes: Screenshot image data
            url: Optional URL context
        
        Returns:
            Visual analysis results
        """
        try:
            # Load image
            image = Image.open(io.BytesIO(image_bytes))
            
            prompt = f"""You are a visual security analyst specializing in phishing detection.

Analyze this website screenshot for visual phishing indicators.
{f"URL: {url}" if url else ""}

Provide analysis in JSON format:
{{
    "verdict": "phishing" or "legitimate" or "suspicious",
    "confidence": 0.0 to 1.0,
    "visual_analysis": "Detailed description of what you see",
    "brand_indicators": [
        {{"brand": "Company name", "authentic": true/false, "reasoning": "..."}}
    ],
    "suspicious_elements": [
        {{"element": "login form/button/etc", "concern": "...", "severity": "high/medium/low"}}
    ],
    "trust_indicators": ["SSL badge", "Official logos", ...],
    "design_quality": "professional/amateur/suspicious",
    "recommendations": ["Action 1", "Action 2", ...],
    "risk_score": 0 to 100
}}

Focus on:
- Brand impersonation attempts
- Visual quality and professionalism
- Login forms and credential requests
- Trust badges and security indicators
- Design inconsistencies
- Urgent messages or pop-ups
"""
            
            response = self.model.generate_content([prompt, image])
            text = response.text.strip()
            
            # Remove markdown code blocks if present
            if text.startswith("```json"):
                text = text[7:]
            if text.startswith("```"):
                text = text[3:]
            if text.endswith("```"):
                text = text[:-3]
            
            result = json.loads(text.strip())
            return result
        except Exception as e:
            return {
                "verdict": "error",
                "confidence": 0.0,
                "visual_analysis": f"Analysis failed: {str(e)}",
                "brand_indicators": [],
                "suspicious_elements": [],
                "trust_indicators": [],
                "design_quality": "unknown",
                "recommendations": ["Unable to analyze. Please try again."],
                "risk_score": 0
            }
    
    async def generate_security_training(self, scenario_type: str = "general") -> Dict[str, Any]:
        """
        Generate interactive security awareness training content.
        
        Args:
            scenario_type: Type of training scenario (general, email, url, social)
        
        Returns:
            Training content and quiz
        """
        prompt = f"""Create an engaging security awareness training module about {scenario_type} phishing attacks.

Generate training content in JSON format:
{{
    "title": "Training module title",
    "description": "Brief overview",
    "learning_objectives": ["Objective 1", "Objective 2", ...],
    "scenario": {{
        "title": "Realistic scenario title",
        "description": "Detailed scenario description",
        "example": "Concrete example of the attack"
    }},
    "key_points": [
        {{"point": "Important concept", "explanation": "Why it matters"}},
        {{"point": "Warning sign", "explanation": "How to spot it"}}
    ],
    "quiz": [
        {{
            "question": "Quiz question",
            "options": ["Option A", "Option B", "Option C", "Option D"],
            "correct_answer": 0,
            "explanation": "Why this is correct"
        }}
    ],
    "real_world_examples": ["Example 1", "Example 2", ...],
    "best_practices": ["Practice 1", "Practice 2", ...],
    "resources": ["Resource 1", "Resource 2", ...]
}}

Make it:
- Engaging and practical
- Easy to understand
- Actionable
- Relevant to real-world scenarios
"""
        
        try:
            response = self.model.generate_content(prompt)
            text = response.text.strip()
            
            # Remove markdown code blocks if present
            if text.startswith("```json"):
                text = text[7:]
            if text.startswith("```"):
                text = text[3:]
            if text.endswith("```"):
                text = text[:-3]
            
            result = json.loads(text.strip())
            return result
        except Exception as e:
            return {
                "title": "Training Module",
                "description": "Security awareness training",
                "error": f"Generation failed: {str(e)}"
            }
    
    async def explain_threat(self, threat_description: str) -> Dict[str, Any]:
        """
        Provide detailed explanation of a security threat in plain language.
        
        Args:
            threat_description: Description of the threat to explain
        
        Returns:
            Easy-to-understand explanation
        """
        prompt = f"""You are a cybersecurity educator. Explain this security concept in simple terms:

{threat_description}

Provide explanation in JSON format:
{{
    "simple_explanation": "Easy-to-understand explanation for non-technical users",
    "technical_details": "More detailed technical explanation",
    "how_it_works": "Step-by-step breakdown",
    "why_dangerous": "Why this is a threat",
    "protection_steps": [
        {{"step": "Action to take", "why": "Why it helps"}},
        {{"step": "Another action", "why": "Why it helps"}}
    ],
    "real_examples": ["Example 1", "Example 2"],
    "related_threats": ["Related threat 1", "Related threat 2"]
}}

Make it accessible and actionable.
"""
        
        try:
            response = self.model.generate_content(prompt)
            text = response.text.strip()
            
            # Remove markdown code blocks if present
            if text.startswith("```json"):
                text = text[7:]
            if text.startswith("```"):
                text = text[3:]
            if text.endswith("```"):
                text = text[:-3]
            
            result = json.loads(text.strip())
            return result
        except Exception as e:
            return {
                "simple_explanation": "Unable to generate explanation",
                "error": str(e)
            }
