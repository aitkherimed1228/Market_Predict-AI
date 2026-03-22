"""
Agent n8n - Délègue le raisonnement et l'orchestration à un workflow n8n
"""
import requests
import json
import logging
from typing import Dict, Optional
import pandas as pd
from datetime import datetime

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))

from config.config import N8N_CONFIG

class N8nAgent:
    """
    Agent qui envoie les données de prédiction à n8n pour analyse via Webhook
    """
    
    def __init__(self):
        """Initialiser l'agent n8n"""
        self.logger = logging.getLogger(__name__)
        self.webhook_url = N8N_CONFIG['webhook_url']
        
    async def analyze_prediction(self, prediction_data: Dict, 
                                historical_data: pd.DataFrame = None) -> Dict:
        """
        Envoyer les données à n8n et récupérer l'analyse
        
        Args:
            prediction_data: Données de prédiction (structure identique à ReasoningAgent)
            historical_data: Données historiques (optionnel)
            
        Returns:
            Dictionnaire avec l'analyse structurée
        """
        self.logger.info(f"Envoi des données vers n8n: {self.webhook_url}")
        
        # Préparer le payload
        payload = {
            "prediction_data": prediction_data,
            "timestamp": datetime.now().isoformat()
        }
        
        # Ajouter des métadonnées historiques si disponibles
        if historical_data is not None and not historical_data.empty:
            payload["market_context"] = {
                "last_close": float(historical_data['Close'].iloc[-1]),
                "volatility": float(historical_data['Close'].pct_change().std()),
                "trend_20d": float(historical_data['Close'].pct_change(periods=20).iloc[-1])
            }
            
        # Debug Log
        self.logger.info(f"Payload sent to n8n: {json.dumps(payload, default=str)[:500]}...")

        try:
            # Appel Synchrone au Webhook n8n (Timeout augmenté pour LLM local)
            response = requests.post(self.webhook_url, json=payload, timeout=120)
            
            if response.status_code == 200:
                result_json = response.json()
                
                # On s'attend à ce que n8n nous renvoie une structure compatible
                # Si n8n renvoie juste du texte, on l'enveloppe
                
                # Format attendu par l'UI:
                # {
                #   'analysis': {
                #       'signal_de_trading': '...',
                #       'analyse_stratégique': '...',
                #       ...
                #   }
                # }
                
                if 'analysis' not in result_json:
                    # Fallback si format différent
                    return {
                        'analysis': {
                            'signal_de_trading': 'Réponse n8n Reçue',
                            'détails': str(result_json)
                        }
                    }
                
                return result_json
            else:
                self.logger.error(f"Erreur n8n: {response.status_code} - {response.text}")
                return self._fallback_error(f"Erreur HTTP {response.status_code}")
                
        except Exception as e:
            self.logger.error(f"Exception appel n8n: {str(e)}")
            return self._fallback_error(str(e))

    def _fallback_error(self, error_msg: str) -> Dict:
        """Réponse par défaut en cas d'erreur"""
        return {
            'analysis': {
                'signal_de_trading': 'ERREUR COMMUNICATION',
                'analyse_stratégique': f"Impossible de joindre le workflow n8n.\nErreur: {error_msg}\n\nVérifiez que le docker n8n tourne et que le workflow est actif."
            }
        }
