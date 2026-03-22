import requests
import sys
import os

# Add parent directory to path to allow importing config if needed, 
# but for this test we will just use the hardcoded URL to avoid import issues
# from config.config import N8N_CONFIG

url = "http://localhost:5678/webhook/trading-assistant-ollama"

payload = {
    "prediction_data": {
        "symbol": "AAPL",
        "price": 259.39,
        "rsi": 71,
        "trend": "bullish"
    }
}

print(f"Testing connection to: {url}")
print(f"Payload: {payload}")

try:
    response = requests.post(url, json=payload)
    print(f"Status Code: {response.status_code}")
    print("Response JSON:", response.json())
except Exception as e:
    print(f"Connection Error: {e}")
