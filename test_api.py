"""Test script to verify Google Gemini API is working"""

import google.generativeai as genai
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

print(f"API Key found: {api_key[:20]}..." if api_key else "No API key found")

# Configure API
genai.configure(api_key=api_key)

# Test simple generation
try:
    model = genai.GenerativeModel('gemini-1.5-flash')
    response = model.generate_content("Say hello and confirm you're working!")
    
    print("\n✅ API Connection Successful!")
    print(f"Response: {response.text}")
    
except Exception as e:
    print(f"\n❌ API Error: {str(e)}")
    import traceback
    traceback.print_exc()
