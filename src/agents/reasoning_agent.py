"""
Agent de Raisonnement - Utilise Claude pour valider et expliquer les prédictions
"""
import json
import logging
from typing import Dict, List, Optional
from pathlib import Path
import pandas as pd
from datetime import datetime

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from config.config import DATA_DIR


class ReasoningAgent:
    """
    Agent responsable de fournir des informations contextuelles,
    d'analyser les tendances et d'expliquer les prédictions
    """
    
    def __init__(self):
        """Initialiser l'agent de raisonnement"""
        self.logger = logging.getLogger(__name__)
    
    async def analyze_prediction(self, prediction_data: Dict, 
                                historical_data: pd.DataFrame = None) -> Dict:
        """
        Analyser et expliquer une prédiction en utilisant Claude
        
        Args:
            prediction_data: Données de prédiction de l'agent 1
            historical_data: Données historiques optionnelles
            
        Returns:
            Dictionnaire avec l'analyse enrichie
        """
        ticker = prediction_data['ticker']
        last_price = prediction_data['last_known_price']
        predictions = prediction_data['predictions']
        
        # Calculer les changements de prix
        price_changes = []
        for pred in predictions:
            change = ((pred['predicted_price'] - last_price) / last_price) * 100
            price_changes.append({
                'date': pred['date'],
                'predicted_price': pred['predicted_price'],
                'change_percent': round(change, 2)
            })
        
        # Construire le prompt pour Claude
        prompt = self._build_analysis_prompt(ticker, last_price, price_changes, historical_data)
        
        # Appeler l'API Claude
        try:
            response = await self._call_claude_api(prompt)
            analysis = self._parse_claude_response(response)
            
            # Enrichir avec nos propres analyses
            analysis['technical_signals'] = self._analyze_technical_signals(historical_data)
            analysis['confidence_level'] = self._calculate_confidence(price_changes, historical_data)
            
            result = {
                'ticker': ticker,
                'predictions': price_changes,
                'analysis': analysis,
                'timestamp': datetime.now().isoformat()
            }
            
            return result
            
        except Exception as e:
            self.logger.error(f"Erreur lors de l'analyse: {str(e)}")
            raise
    
    def _build_analysis_prompt(self, ticker: str, last_price: float, 
                               price_changes: List[Dict], 
                               historical_data: pd.DataFrame = None) -> str:
        """Construire le prompt pour Claude"""
        
        # Informations de base
        prompt = f"""Agis en tant qu'Assistant de Trading Financier Senior. Analyse l'action {ticker} et fournis une recommandation claire.

Prix actuel: ${last_price:.2f}

Prédictions (Modèle LSTM):
"""
        for pc in price_changes:
            prompt += f"- {pc['date']}: ${pc['predicted_price']:.2f} ({pc['change_percent']:+.2f}%)\n"
        
        # Ajouter le contexte historique si disponible
        if historical_data is not None and not historical_data.empty:
            recent_volatility = historical_data['Close'].pct_change().std() * 100
            recent_trend = historical_data['Close'].pct_change(periods=20).iloc[-1] * 100
            
            prompt += f"""
Contexte technique (20 jours):
- Tendance: {recent_trend:+.2f}%
- Volatilité: {recent_volatility:.2f}%
- Range: ${historical_data['Low'].tail(20).min():.2f} - ${historical_data['High'].tail(20).max():.2f}
"""
        
        prompt += """
Fournis ton analyse au format suivant :

## Signal de Trading
[L'UN DES SUIVANTS : ACHETER / VENDRE / CONSERVER]

## Analyse Stratégique
[Ton raisonnement détaillé expliquant le signal, basé sur les prédictions et la tendance]

## Facteurs Clés
- [Facteur positif ou négatif]
- [Facteur positif ou négatif]

## Gestion des Risques
[Points d'invalidation du scénario ou avertissements]

Soyez direct, professionnel et orienté vers l'action.
"""
        return prompt
    
    async def _call_claude_api(self, prompt: str) -> str:
        """Appeler l'API Claude (Simulé ici)"""
        # Simulation
        return self._simulate_claude_response(prompt)
    
    def _simulate_claude_response(self, prompt: str) -> str:
        """Simuler une réponse de Claude"""
        return """
## Signal de Trading
ACHETER

## Analyse Stratégique
Le modèle LSTM prédit une croissance régulière sur les 7 prochains jours, soutenue par une volatilité modérée. La tendance technique de fond reste haussière, suggérant une continuation du mouvement. Les prédictions indiquent un potentiel de gain supérieur au risque estimé à court terme.

## Facteurs Clés
- Convergence haussière des prédictions
- Volatilité contenue favorisant une entrée stable
- Tendance technique alignée avec les prédictions

## Gestion des Risques
Surveiller une clôture sous le plus bas récent qui invaliderait ce scénario haussier. Prudence si le volume diminue lors de la hausse prédite.
"""
    
    def _parse_claude_response(self, response: str) -> Dict:
        """Parser la réponse de Claude en structure"""
        sections = {}
        current_section = None
        current_content = []
        
        for line in response.split('\n'):
            if line.startswith('##'):
                if current_section:
                    sections[current_section] = '\n'.join(current_content).strip()
                current_section = line.replace('#', '').strip().lower().replace(' ', '_')
                current_content = []
            else:
                current_content.append(line)
        
        # Ajouter la dernière section
        if current_section:
            sections[current_section] = '\n'.join(current_content).strip()
        
        return sections
    
    def _analyze_technical_signals(self, df: pd.DataFrame = None) -> Dict:
        """Analyser les signaux techniques"""
        if df is None or df.empty:
            return {}
        
        signals = {}
        
        # RSI
        if 'RSI' in df.columns:
            last_rsi = df['RSI'].iloc[-1]
            if last_rsi > 70:
                signals['rsi'] = 'Suracheté (RSI > 70)'
            elif last_rsi < 30:
                signals['rsi'] = 'Survendu (RSI < 30)'
            else:
                signals['rsi'] = f'Neutre (RSI: {last_rsi:.2f})'
        
        # MACD
        if 'MACD' in df.columns and 'Signal_Line' in df.columns:
            macd_diff = df['MACD'].iloc[-1] - df['Signal_Line'].iloc[-1]
            if macd_diff > 0:
                signals['macd'] = 'Signal haussier (MACD > Signal)'
            else:
                signals['macd'] = 'Signal baissier (MACD < Signal)'
        
        # Moving Averages
        if 'MA_7' in df.columns and 'MA_21' in df.columns:
            ma7 = df['MA_7'].iloc[-1]
            ma21 = df['MA_21'].iloc[-1]
            
            if ma7 > ma21:
                signals['moving_averages'] = 'Tendance haussière (MA7 > MA21)'
            else:
                signals['moving_averages'] = 'Tendance baissière (MA7 < MA21)'
        
        return signals
    
    def _calculate_confidence(self, predictions: List[Dict], 
                            historical_data: pd.DataFrame = None) -> str:
        """Calculer un niveau de confiance pour la prédiction"""
        # Logique simple basée sur la volatilité et le changement prédit
        
        if not predictions:
            return 'Inconnue'
        
        # Calculer le changement moyen prédit
        avg_change = sum(abs(p['change_percent']) for p in predictions) / len(predictions)
        
        # Critères simples
        if avg_change < 2:
            confidence = 'Élevée'
        elif avg_change < 5:
            confidence = 'Moyenne'
        else:
            confidence = 'Faible'
        
        return confidence
    
    async def get_stock_context(self, ticker: str) -> Dict:
        """
        Obtenir des informations contextuelles sur une action
        
        Args:
            ticker: Symbole de l'action
            
        Returns:
            Dictionnaire avec les informations contextuelles
        """
        prompt = f"""Fournis un contexte complet sur l'action {ticker}:

1. **Description de l'entreprise**: Secteur, activités principales, position sur le marché
2. **Tendances récentes**: Performance récente et événements importants
3. **Fondamentaux clés**: Métriques importantes à surveiller
4. **Perspectives**: Vision à court et moyen terme

Sois factuel et concis."""
        
        try:
            response = await self._call_claude_api(prompt)
            
            return {
                'ticker': ticker,
                'context': response,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            self.logger.error(f"Erreur lors de la récupération du contexte: {str(e)}")
            return {
                'ticker': ticker,
                'context': f"Erreur: {str(e)}",
                'timestamp': datetime.now().isoformat()
            }
    
    def generate_report(self, prediction_data: Dict, analysis: Dict) -> str:
        """
        Générer un rapport complet
        
        Args:
            prediction_data: Données de prédiction
            analysis: Analyse de l'agent de raisonnement
            
        Returns:
            Rapport formaté en markdown
        """
        ticker = prediction_data['ticker']
        last_price = prediction_data['last_known_price']
        predictions = analysis['predictions']
        
        report = f"""# Rapport d'Analyse - {ticker}

## Informations Générales
- **Action**: {ticker}
- **Prix actuel**: ${last_price:.2f}
- **Date du rapport**: {datetime.now().strftime('%Y-%m-%d %H:%M')}

## Prédictions

"""
        for pred in predictions:
            report += f"- **{pred['date']}**: ${pred['predicted_price']:.2f} ({pred['change_percent']:+.2f}%)\n"
        
        report += f"\n**Niveau de confiance**: {analysis.get('confidence_level', 'N/A')}\n\n"
        
        # Ajouter l'analyse de Claude
        if 'analysis' in analysis:
            for section, content in analysis['analysis'].items():
                title = section.replace('_', ' ').title()
                report += f"## {title}\n\n{content}\n\n"
        
        # Ajouter les signaux techniques
        if 'technical_signals' in analysis and analysis['technical_signals']:
            report += "## Signaux Techniques\n\n"
            for signal, value in analysis['technical_signals'].items():
                report += f"- **{signal.upper()}**: {value}\n"
        
        report += "\n---\n*Ce rapport est généré automatiquement et ne constitue pas un conseil financier.*\n"
        
        return report