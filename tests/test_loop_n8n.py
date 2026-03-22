import requests
import json
import time
from datetime import datetime

# URL fournie par l'utilisateur
TEST_URL = "http://localhost:5678/webhook-test/trading-assistant"
PROD_URL = "http://localhost:5678/webhook/trading-assistant"

payload = {
    "prediction_data": {
        "ticker": "TEST-AAPL",
        "last_known_price": 150.0,
        "predictions": [
            {"date": "2024-01-01", "predicted_price": 152.0, "change_percent": 1.33}
        ]
    },
    "timestamp": datetime.now().isoformat()
}

print(f"🕵️‍♂️ MODE DÉTECTIVE ACTIVÉ")
print(f"Cible : {TEST_URL}")
print("------------------------------------------------")
print("👉 Etape 1 : Allez dans n8n")
print("👉 Etape 2 : Cliquez sur 'Execute Workflow' (Bouton Orange)")
print("👉 Etape 3 : Attendez que le script détecte l'écoute...")
print("------------------------------------------------")

for i in range(30):
    try:
        print(f"Tentative {i+1}/30...", end="\r")
        response = requests.post(TEST_URL, json=payload, timeout=2)
        
        if response.status_code == 200:
            print(f"\n\n✅ SUCCÈS ! Connexion établie !")
            print("Le workflow a reçu les données.")
            print("Maintenant, pour que l'App marche tout le temps :")
            print("1. Cliquez sur 'Publish' / 'Save' dans n8n.")
            print("2. ACTIVEZ le bouton en haut à droite (Doit être VERT).")
            break
        elif response.status_code == 404:
            # 404 normal si n'écoute pas encore
            pass
            
    except Exception as e:
        pass
    
    time.sleep(1)

else:
    print(f"\n\n❌ Échec après 30 secondes.")
    print("Si vous aviez bien cliqué sur 'Execute Workflow', alors l'URL est peut-être mauvaise.")
    print("Vérifiez l'URL dans le nœud Webhook > Webhook URLs > Test.")
