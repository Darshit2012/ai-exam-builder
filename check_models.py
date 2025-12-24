"""Check available models with the current API key"""

import google.generativeai as genai
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

print(f"✅ API Key found: {api_key[:20]}...")
print(f"\n🔍 Checking available models...\n")

# Configure API
genai.configure(api_key=api_key)

try:
    # List all available models
    models = genai.list_models()
    
    print("=" * 70)
    print("AVAILABLE MODELS:")
    print("=" * 70)
    
    valid_models = []
    for model in models:
        print(f"\n📌 Model: {model.name}")
        print(f"   Display Name: {model.display_name}")
        
        # Check if it supports generateContent
        if hasattr(model, 'supported_generation_methods'):
            methods = model.supported_generation_methods
            print(f"   Supported Methods: {methods}")
            
            if 'generateContent' in methods:
                valid_models.append(model.name)
                model_short_name = model.name.split('/')[-1]
                print(f"   ✅ Can use for generateContent as: '{model_short_name}'")
        
        if hasattr(model, 'input_token_limit'):
            print(f"   Max Input Tokens: {model.input_token_limit}")
    
    print("\n" + "=" * 70)
    print("MODELS THAT SUPPORT generateContent:")
    print("=" * 70)
    for model_name in valid_models:
        short_name = model_name.split('/')[-1]
        print(f"✅ {short_name}")
    
    if not valid_models:
        print("❌ No models available for generateContent!")
    
    # Try to test with the first available model
    if valid_models:
        test_model_name = valid_models[0].split('/')[-1]
        print(f"\n🧪 Testing with first available model: {test_model_name}")
        print("=" * 70)
        
        try:
            model = genai.GenerativeModel(test_model_name)
            response = model.generate_content("Say 'Hello, I am working!'")
            print(f"✅ SUCCESS! Model response:\n{response.text}")
        except Exception as e:
            print(f"❌ Error testing model: {str(e)}")
    
except Exception as e:
    print(f"❌ Error listing models: {str(e)}")
    import traceback
    traceback.print_exc()
