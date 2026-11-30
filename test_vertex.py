"""
Minimal Vertex AI test script
Run: python test_vertex.py
"""

import os
from dotenv import load_dotenv
import vertexai
from vertexai.generative_models import GenerativeModel, GenerationConfig

load_dotenv()

PROJECT_ID = os.getenv("VERTEX_PROJECT_ID")
if not PROJECT_ID:
    print("❌ No project ID found in .env (set VERTEX_PROJECT_ID)")
    exit(1)
LOCATION = "us-central1"
MODEL_NAME = "gemini-2.5-flash"  # Stable model

print(f"🔑 Project: {PROJECT_ID}")
print(f"📍 Location: {LOCATION}")
print(f"🧠 Model: {MODEL_NAME}")

# Initialize Vertex AI
vertexai.init(project=PROJECT_ID, location=LOCATION)
print("✅ Vertex AI initialized")

# Create the model
model = GenerativeModel(MODEL_NAME)
print(f"✅ Model created: {MODEL_NAME}")

# Test with a simple prompt
try:
    print("\n📤 Sending test prompt...")
    response = model.generate_content(
        "Say 'Hello, Vertex AI is working!'",
        generation_config=GenerationConfig(max_output_tokens=50)
    )
    print(f"✅ Success! Response: {response.text}")
except Exception as e:
    print(f"❌ Error: {e}")