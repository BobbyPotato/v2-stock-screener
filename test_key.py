"""
Test your Gemini API key
Run: python test_key.py
"""

import os
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
if not API_KEY:
    print("❌ No API key found in .env (set GEMINI_API_KEY)")
    exit(1)

print(f"🔑 Testing API key: {API_KEY[:20]}...")

try:
    genai.configure(api_key=API_KEY)
    model = genai.GenerativeModel('gemini-1.5-flash')
    response = model.generate_content("Say 'Hello, API key is working!'")
    print("✅ SUCCESS!")
    print(f"Response: {response.text}")
except Exception as e:
    print(f"❌ FAILED: {e}")
    print("\n💡 If you got an error, the AQ. key format may not be supported")
    print("   by this version of the google-generativeai library.")
    print("\nTry upgrading:")
    print("   pip install --upgrade google-generativeai")