"""
LLM Configuration Module
=========================

Handles Google Generative AI model configuration.

Refactored from original src/llm_handler.py
"""

import os
import google.generativeai as genai
from dotenv import load_dotenv


def configure_llm(api_key: str = None):
    """
    Loads the API key and configures the Google Generative AI model.
    
    Args:
        api_key: Optional API key. If not provided, loads from .env
        
    Raises:
        ValueError: If API key is not found
    """
    if not api_key:
        load_dotenv()
        api_key = os.getenv("GOOGLE_API_KEY")
    
    if not api_key:
        raise ValueError(
            "GOOGLE_API_KEY not found. Please set it in your .env file or pass it as parameter."
        )
    
    genai.configure(api_key=api_key)


def get_llm_model(model_name: str = 'gemini-2.5-flash'):
    """
    Returns a configured Generative AI model instance.
    
    Args:
        model_name: Name of the model to use (valid: 'gemini-1.5-flash', 'gemini-pro')
        
    Returns:
        GenerativeModel instance
    """
    return genai.GenerativeModel(model_name)
