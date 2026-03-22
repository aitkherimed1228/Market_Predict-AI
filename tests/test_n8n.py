import requests
import json
from datetime import datetime

# --- CONFIGURATION ---
BASE_URL = "http://localhost:5678"
WEBHOOK_PATH = "trading-assistant"

# Données de test
payload = {
    "prediction_data": {
        "ticker": "TEST-AAPL",
        "last_known_price": 150.0,
        "predictions": [
            {"date": "2024-01-01", "predicted_price": 152.0, "change_percent": 1.33},
            {"date": "2024-01-02", "predicted_price": 155.0, "change_percent": 3.33}
        ]
    },
    "timestamp": datetime.now().isoformat()
}

def test_url(url, name):
    print(f"\n📡 TEST {name} : {url}")
    try:
        response = requests.post(url, json=payload, timeout=5)
        print(f"📥 Status : {response.status_code}")
        
        if response.status_code == 200:
            print(f"✅ SUCCÈS ! n8n a reçu les données.")
            print(f"   Réponse : {response.text[:100]}...")
            return True
        elif response.status_code == 404:
            print(f"❌ 404 - Non trouvé.")
            return False
        else:
            print(f"⚠️  Code inattendu : {response.status_code}")
            return False
            
    except Exception as e:
        print(f"❌ Échec connexion : {e}")
        return False

print("🔍 DIAGNOSTIC N8N")
print("-------------------")

# 1. Test URL de Production (Nécessite activation)
prod_url = f"{BASE_URL}/webhook/{WEBHOOK_PATH}"
prod_success = test_url(prod_url, "PRODUCTION (Workflow Activé)")

if not prod_success:
    print("\n💡 L'URL de production ne répond pas. Testons le mode 'Éditeur'...")
    
    # 2. Test URL de Test (Nécessite clic sur 'Execute Workflow')
    test_url_val = f"{BASE_URL}/webhook-test/{WEBHOOK_PATH}"
    print(f"\n👉 ACTION REQUISE : Dans n8n, cliquez sur le bouton orange 'Execute Workflow' MAINTENANT.")
    input("⌨️  Appuyez sur Entrée ici une fois que c'est fait...")
    
    test_success = test_url(test_url_val, "TEST (Mode Éditeur)")
    
    if test_success:
        print("\n🎉 SUPER ! La connexion fonctionne en mode Test.")
        print("Pour que cela marche dans l'Application (mode Production), vous devez :")
        print("1. Sauvegarder (Bouton 'Save' ou 'Publish' en haut à droite)")
        print("2. Activer le toggle 'Active' (doit être VERT)")
