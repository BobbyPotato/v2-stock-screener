"""
List available Gemini models
Run: python list_models.py
"""

import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

if not api_key:
    print("❌ No API key found in .env")
    exit(1)

print(f"🔑 API key loaded: {api_key[:20]}...")

client = genai.Client(api_key=api_key)

# Try to list available models
try:
    # Try different methods to list models
    print("\n📋 Attempting to list models...")
    
    # Method 1: Direct list
    for model in client.models.list():
        print(f"  - {model.name}")
    
except Exception as e:
    print(f"⚠️ Could not list models: {e}")
    print("\n💡 Trying alternative approach...")
    
    # Method 2: Try common model names
    test_models = [
        'gemini-1.5-flash',
        'gemini-1.5-pro',
        'gemini-pro',
        'models/gemini-1.5-flash',
        'models/gemini-1.5-pro',
    ]
    
    print("\n🔍 Testing common model names:")
    for model_name in test_models:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents="Say hello"
            )
            print(f"  ✅ {model_name} - WORKS!")
            print(f"     Response: {response.text[:50]}...")
        except Exception as e:
            print(f"  ❌ {model_name} - {str(e)[:50]}...")