import requests
import json

# URL test configurée dans config.py
url = "http://localhost:5678/webhook-test/trading-assistant-ollama"

# Payload simple pour le test de connectivité
payload = {
    "prediction_data": {
        "ticker": "AAPL",
        "last_known_price": 150.0,
        "predictions": [
             {"date": "2024-01-01", "predicted_price": 155.0}
        ]
    },
    "timestamp": "2024-01-01T12:00:00"
}

print(f"Test de connexion vers : {url}")
print("-" * 50)

try:
    response = requests.post(url, json=payload, timeout=10)
    
    print(f"Status Code: {response.status_code}")
    
    if response.status_code == 200:
        print("\nSuccès ! Réponse de n8n :")
        try:
            print(json.dumps(response.json(), indent=2))
        except:
            print(response.text)
    else:
        print(f"\nErreur : {response.text}")
        
except Exception as e:
    print(f"\nException : {str(e)}")
    print("Vérifiez que n8n est lancé et que le workflow est en mode 'Listening' (bouton 'Execute Workflow')")
