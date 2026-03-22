import requests
import json

url = "http://localhost:5678/webhook/trading-assistant-mistral"

payload = {
    "prediction_data": {
        "symbol": "BTC-USD",
        "price": 42000.50,
        "rsi": 65,
        "trend": "bullish"
    },
    "timestamp": "2024-01-28T10:00:00"
}

print(f"Testing Mistral Connection to: {url}")
print(f"Payload: {json.dumps(payload, indent=2)}")

try:
    response = requests.post(url, json=payload, timeout=30)
    print(f"Status Code: {response.status_code}")
    if response.status_code == 200:
        print("Success! Response:", response.json())
    else:
        print("Error Response:", response.text)
except Exception as e:
    print(f"Connection Failed: {e}")
