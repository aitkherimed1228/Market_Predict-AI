import requests

url = "http://localhost:5678/webhook-test/trading-assistant-ollama"
payload = {
    "symbol": "AAPL",
    "horizon": 7
}

try:
    print(f"Testing connection to: {url}")
    print(f"Payload: {payload}")
    response = requests.post(url, json=payload)
    if response.status_code == 200:
        print("Succès ! Réponse de n8n :", response.json())
    else:
        print(f"Erreur {response.status_code}: {response.text}")
except Exception as e:
    print(f"Erreur de connexion : {e}")
