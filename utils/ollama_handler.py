"""
Ollama LLM Handler for local model inference
Provides unlimited free question generation using local models
"""

import requests
import json
from typing import Optional, Dict, Any
import time

class OllamaHandler:
    """Handler for Ollama local LLM API"""
    
    def __init__(self, base_url: str = "http://localhost:11434", model: str = "llama3.1"):
        """
        Initialize Ollama handler
        
        Args:
            base_url: Ollama API endpoint (default: http://localhost:11434)
            model: Model name (default: llama3.1)
        """
        self.base_url = base_url
        self.model = model
        self.api_url = f"{base_url}/api/generate"
        
    def is_available(self) -> bool:
        """Check if Ollama server is running"""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=2)
            return response.status_code == 200
        except:
            return False
    
    def list_models(self) -> list:
        """Get list of installed models"""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                data = response.json()
                return [model['name'] for model in data.get('models', [])]
            return []
        except:
            return []
    
    def generate(self, prompt: str, temperature: float = 0.7, max_tokens: int = 2000) -> Optional[str]:
        """
        Generate text using Ollama
        
        Args:
            prompt: Input prompt
            temperature: Sampling temperature (0.0 to 1.0)
            max_tokens: Maximum tokens to generate
            
        Returns:
            Generated text or None if failed
        """
        try:
            payload = {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "num_predict": max_tokens
                }
            }
            
            response = requests.post(
                self.api_url,
                json=payload,
                timeout=60  # 60 second timeout for generation
            )
            
            if response.status_code == 200:
                result = response.json()
                return result.get('response', '')
            else:
                print(f"Ollama API error: {response.status_code}")
                return None
                
        except requests.exceptions.Timeout:
            print("Ollama request timed out")
            return None
        except Exception as e:
            print(f"Ollama generation error: {str(e)}")
            return None
    
    def generate_content(self, prompt: str, temperature: float = 0.7) -> Optional[str]:
        """
        Wrapper for generate() to match Google Gemini API interface
        
        Args:
            prompt: Input prompt
            temperature: Sampling temperature
            
        Returns:
            Generated text or None if failed
        """
        return self.generate(prompt, temperature=temperature)


def test_ollama_connection(base_url: str = "http://localhost:11434") -> Dict[str, Any]:
    """
    Test Ollama connection and return status
    
    Returns:
        dict: Status information including availability and installed models
    """
    handler = OllamaHandler(base_url=base_url)
    
    result = {
        "available": handler.is_available(),
        "models": [],
        "base_url": base_url
    }
    
    if result["available"]:
        result["models"] = handler.list_models()
    
    return result


# Recommended models for question generation
RECOMMENDED_MODELS = {
    "llama3.1": {
        "name": "Llama 3.1",
        "size": "4.7GB",
        "speed": "Fast",
        "quality": "Excellent",
        "recommended": True
    },
    "llama3.1:8b": {
        "name": "Llama 3.1 8B",
        "size": "4.7GB",
        "speed": "Fast",
        "quality": "Excellent",
        "recommended": True
    },
    "mistral": {
        "name": "Mistral 7B",
        "size": "4.1GB",
        "speed": "Very Fast",
        "quality": "Very Good",
        "recommended": True
    },
    "phi3": {
        "name": "Phi-3",
        "size": "2.3GB",
        "speed": "Very Fast",
        "quality": "Good",
        "recommended": False
    },
    "gemma2": {
        "name": "Gemma 2",
        "size": "5.4GB",
        "speed": "Fast",
        "quality": "Very Good",
        "recommended": True
    }
}


def get_installation_instructions() -> str:
    """Get Ollama installation instructions"""
    return """
╔══════════════════════════════════════════════════════════════════╗
║           🎯 OLLAMA INSTALLATION INSTRUCTIONS                    ║
╚══════════════════════════════════════════════════════════════════╝

Step 1: Download Ollama
------------------------
Visit: https://ollama.com/download
Download the Windows installer and run it.

Step 2: Install a Model
------------------------
Open PowerShell or Command Prompt and run:

    ollama pull llama3.1

This downloads Llama 3.1 (4.7GB). Wait for download to complete.

Step 3: Verify Installation
----------------------------
Run this command to test:

    ollama run llama3.1 "Hello"

If you see a response, Ollama is working!

Step 4: Return to Exam-Gen
---------------------------
Refresh this page and select "Ollama (Local - Free)" as your provider.

╔══════════════════════════════════════════════════════════════════╗
║                     OTHER RECOMMENDED MODELS                      ║
╚══════════════════════════════════════════════════════════════════╝

Fast & Good Quality:
  ollama pull mistral       (4.1GB - Very fast)
  ollama pull gemma2        (5.4GB - High quality)

Smaller & Faster:
  ollama pull phi3          (2.3GB - Quick responses)

Larger & Best Quality:
  ollama pull llama3.1:70b  (40GB - Requires powerful PC)

╔══════════════════════════════════════════════════════════════════╗
║                    💡 BENEFITS OF OLLAMA                         ║
╚══════════════════════════════════════════════════════════════════╝

✅ Completely FREE - No API costs
✅ UNLIMITED usage - No rate limits
✅ PRIVATE - Data stays on your computer
✅ OFFLINE - Works without internet (after download)
✅ FAST - No network latency

❗ Requirements:
  - 8GB RAM minimum (16GB recommended)
  - 5-10GB free disk space
  - Windows 10/11, macOS, or Linux
"""
