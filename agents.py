# =====================================
# Agents pour le système de prédiction
# =====================================
# Agent1 : Compréhension de la requête utilisateur
# Agent2 : Interprétation et conseil basé sur la prédiction

import re
import os
import numpy as np
import yfinance as yf
from tensorflow.keras.models import load_model
import joblib
from datetime import datetime, timedelta

# -----------------------------
# Configuration
# -----------------------------
MODEL_DIR = "C:\Users\DELL\OneDrive\Bureau\Projet_Trading_Assistant\models"
SCALER_DIR = "C:\Users\DELL\OneDrive\Bureau\Projet_Trading_Assistant\scalers"
WINDOW_SIZE = 60

# Liste des actions disponibles
ACTIONS_DISPONIBLES = {
    "Apple": "AAPL",
    "Tesla": "TSLA",
    "Nvidia": "NVDA",
    "Microsoft": "MSFT",
    "Amazon": "AMZN",
    "Google": "GOOGL"
}

# =============================
# AGENT 1 : Compréhension de la requête
# =============================
class Agent1_QueryParser:
    """
    Agent 1 : Analyse et comprend la demande utilisateur
    - Extrait le ticker de l'action
    - Extrait l'horizon de prédiction
    - Valide les paramètres
    """
    
    def __init__(self, action_list):
        self.action_list = action_list
        self.default_horizon = 5
        self.max_horizon = 30  # Limite de prédiction
    
    def parse(self, query):
        """
        Analyse la requête utilisateur et extrait les paramètres
        
        Args:
            query (str): Requête en langage naturel
            
        Returns:
            dict: {'ticker': str, 'horizon': int, 'action_name': str, 'confidence': str}
        """
        query_lower = query.lower()
        
        # Extraction du ticker
        ticker, action_name, confidence = self._extract_ticker(query_lower)
        
        # Extraction de l'horizon
        horizon = self._extract_horizon(query_lower)
        
        result = {
            'ticker': ticker,
            'horizon': horizon,
            'action_name': action_name,
            'confidence': confidence
        }
        
        return result
    
    def _extract_ticker(self, query):
        """Extrait le ticker de l'action depuis la requête"""
        # Recherche par nom d'entreprise
        for label, symbol in self.action_list.items():
            if label.lower() in query or symbol.lower() in query:
                return symbol, label, "haute"
        
        # Si aucune action trouvée, on cherche des mots-clés alternatifs
        alternatives = {
            'pomme': 'AAPL',
            'voiture électrique': 'TSLA',
            'carte graphique': 'NVDA',
            'windows': 'MSFT',
            'e-commerce': 'AMZN',
            'recherche': 'GOOGL'
        }
        
        for keyword, symbol in alternatives.items():
            if keyword in query:
                action_name = [k for k, v in self.action_list.items() if v == symbol][0]
                return symbol, action_name, "moyenne"
        
        # Par défaut, retourner None pour forcer une clarification
        return None, None, "aucune"
    
    def _extract_horizon(self, query):
        """Extrait l'horizon de prédiction depuis la requête"""
        # Recherche de patterns : "X jour(s)", "X semaine(s)", "X mois"
        patterns = [
            (r"(\d+)\s*jours?", 1),
            (r"(\d+)\s*semaines?", 7),
            (r"(\d+)\s*mois", 30),
            (r"dans\s+(\d+)", 1)  # "dans X" par défaut en jours
        ]
        
        for pattern, multiplier in patterns:
            match = re.search(pattern, query)
            if match:
                value = int(match.group(1))
                horizon = min(value * multiplier, self.max_horizon)
                return horizon
        
        return self.default_horizon
    
    def display_understanding(self, parsed_result):
        """Affiche la compréhension de la requête"""
        print("🤖 AGENT 1 - Analyse de la requête")
        print("=" * 50)
        
        if parsed_result['ticker'] is None:
            print("❌ Aucune action identifiée dans votre demande")
            print(f"📋 Actions disponibles : {', '.join(self.action_list.keys())}")
            return False
        
        print(f"✓ Action identifiée : {parsed_result['action_name']} ({parsed_result['ticker']})")
        print(f"✓ Horizon de prédiction : {parsed_result['horizon']} jour(s)")
        print(f"✓ Niveau de confiance : {parsed_result['confidence']}")
        print()
        return True


# =============================
# AGENT 2 : Interprétation et conseil
# =============================
class Agent2_Advisor:
    """
    Agent 2 : Génère une interprétation et des conseils financiers
    - Analyse la tendance prédite
    - Calcule les métriques de variation
    - Fournit des recommandations personnalisées
    """
    
    def __init__(self):
        self.risk_profiles = {
            'conservateur': {'threshold': 2, 'advice': 'prudent'},
            'modéré': {'threshold': 5, 'advice': 'équilibré'},
            'dynamique': {'threshold': 10, 'advice': 'opportuniste'}
        }
    
    def interpret(self, ticker, action_name, current_price, predictions, horizon):
        """
        Génère une interprétation complète des prédictions
        
        Args:
            ticker (str): Symbole de l'action
            action_name (str): Nom de l'action
            current_price (float): Prix actuel
            predictions (np.array): Prix prédits
            horizon (int): Nombre de jours
            
        Returns:
            str: Rapport d'analyse complet
        """
        print("🤖 AGENT 2 - Analyse et recommandations")
        print("=" * 50)
        
        # Calcul des métriques
        final_price = predictions[-1]
        diff = final_price - current_price
        pct_change = (diff / current_price) * 100
        
        # Analyse de tendance
        trend = self._analyze_trend(predictions)
        volatility = self._calculate_volatility(predictions)
        
        # Génération du rapport
        report = self._generate_report(
            ticker, action_name, current_price, final_price,
            diff, pct_change, horizon, trend, volatility
        )
        
        return report
    
    def _analyze_trend(self, predictions):
        """Analyse la tendance des prédictions"""
        if len(predictions) < 2:
            return "stable"
        
        # Calcul de la pente moyenne
        slopes = np.diff(predictions)
        avg_slope = np.mean(slopes)
        
        if avg_slope > 0.5:
            return "haussière forte"
        elif avg_slope > 0:
            return "haussière modérée"
        elif avg_slope > -0.5:
            return "baissière modérée"
        else:
            return "baissière forte"
    
    def _calculate_volatility(self, predictions):
        """Calcule la volatilité des prédictions"""
        if len(predictions) < 2:
            return 0.0
        
        returns = np.diff(predictions) / predictions[:-1] * 100
        volatility = np.std(returns)
        return volatility
    
    def _generate_report(self, ticker, action_name, current, final, diff, pct, horizon, trend, volatility):
        """Génère le rapport d'analyse complet"""
        report = []
        
        # En-tête
        report.append(f"📊 ANALYSE DE {action_name} ({ticker})")
        report.append("=" * 50)
        report.append("")
        
        # Prix et variation
        report.append("💰 SITUATION ACTUELLE ET PRÉVISION")
        report.append(f"   Prix actuel       : {current:.2f} $")
        report.append(f"   Prix prédit (J+{horizon}) : {final:.2f} $")
        report.append(f"   Variation prévue  : {diff:+.2f} $ ({pct:+.2f}%)")
        report.append("")
        
        # Analyse de tendance
        report.append("📈 ANALYSE TECHNIQUE")
        report.append(f"   Tendance          : {trend}")
        report.append(f"   Volatilité        : {volatility:.2f}%")
        report.append(f"   Signal            : {'🟢 Positif' if diff > 0 else '🔴 Négatif'}")
        report.append("")
        
        # Recommandations par profil
        report.append("💡 RECOMMANDATIONS PAR PROFIL D'INVESTISSEUR")
        report.append("")
        
        # Investisseur conservateur
        report.append("   🛡️  PROFIL CONSERVATEUR")
        if abs(pct) < 2:
            report.append("      → Situation stable, position neutre recommandée")
        elif pct > 2:
            report.append("      → Hausse modérée prévue, envisager un achat prudent")
        else:
            report.append("      → Baisse prévue, éviter l'exposition ou attendre")
        report.append("")
        
        # Investisseur modéré
        report.append("   ⚖️  PROFIL MODÉRÉ")
        if pct > 3:
            report.append("      → Opportunité d'achat avec potentiel de gain")
        elif pct < -3:
            report.append("      → Envisager une réduction de position")
        else:
            report.append("      → Maintenir la position actuelle")
        report.append("")
        
        # Investisseur dynamique
        report.append("   🚀 PROFIL DYNAMIQUE")
        if pct > 1:
            report.append("      → Signal d'achat, opportunité court terme")
        elif pct < -1:
            report.append("      → Possibilité de vente à découvert pour traders expérimentés")
        else:
            report.append("      → Marché peu dynamique, chercher d'autres opportunités")
        report.append("")
        
        # Avertissements
        report.append("⚠️  AVERTISSEMENTS IMPORTANTS")
        report.append("   • Cette prédiction est basée sur des données historiques")
        report.append("   • Les événements économiques/financiers ne sont pas pris en compte")
        report.append("   • La volatilité réelle peut différer des prévisions")
        report.append("   • Ne constitue pas un conseil en investissement")
        report.append("   • Consultez un conseiller financier avant toute décision")
        report.append("")
        
        # Date et disclaimer
        report.append(f"📅 Analyse générée le {datetime.now().strftime('%d/%m/%Y à %H:%M')}")
        report.append("=" * 50)
        
        return "\n".join(report)


# =============================
# Fonctions utilitaires
# =============================
def load_model_and_scaler(ticker):
    """Charge le modèle et le scaler pour un ticker donné"""
    model_path = os.path.join(MODEL_DIR, f"lstm_{ticker}.h5")
    scaler_path = os.path.join(SCALER_DIR, f"scaler_{ticker}.save")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Modèle introuvable pour {ticker}: {model_path}")
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(f"Scaler introuvable pour {ticker}: {scaler_path}")
    
    model = load_model(model_path)
    scaler = joblib.load(scaler_path)
    
    return model, scaler


def predict_future(model, scaler, series, horizon):
    """
    Génère des prédictions futures en utilisant le modèle LSTM
    
    Args:
        model: Modèle LSTM entraîné
        scaler: Scaler pour normalisation/dénormalisation
        series: Données historiques
        horizon: Nombre de jours à prédire
        
    Returns:
        np.array: Prix prédits
    """
    # Normalisation
    scaled = scaler.transform(series)
    
    # Prendre les WINDOW_SIZE derniers points
    sequence = scaled[-WINDOW_SIZE:].copy()
    
    predictions = []
    
    # Prédiction itérative
    for _ in range(horizon):
        # Reshape pour le modèle
        x = sequence.reshape(1, WINDOW_SIZE, 1)
        
        # Prédiction
        pred = model.predict(x, verbose=0)[0][0]
        predictions.append(pred)
        
        # Mise à jour de la séquence (glissement)
        sequence = np.append(sequence[1:], [[pred]], axis=0)
    
    # Dénormalisation
    predictions_real = scaler.inverse_transform(
        np.array(predictions).reshape(-1, 1)
    )
    
    return predictions_real.flatten()


# =============================
# Pipeline complet
# =============================
def run_agents_pipeline(user_query, action_list=ACTIONS_DISPONIBLES):
    """
    Pipeline complet d'analyse avec les deux agents
    
    Args:
        user_query (str): Requête utilisateur en langage naturel
        action_list (dict): Dictionnaire des actions disponibles
    """
    print("\n" + "=" * 50)
    print("🚀 SYSTÈME DE PRÉDICTION D'ACTIONS - AGENTS IA")
    print("=" * 50)
    print(f"📝 Requête : \"{user_query}\"")
    print()
    
    try:
        # ===== AGENT 1 : Compréhension =====
        agent1 = Agent1_QueryParser(action_list)
        parsed = agent1.parse(user_query)
        
        if not agent1.display_understanding(parsed):
            return  # Arrêt si action non identifiée
        
        # Extraction des paramètres
        ticker = parsed['ticker']
        horizon = parsed['horizon']
        action_name = parsed['action_name']
        
        # ===== Récupération des données =====
        print("📊 Récupération des données historiques...")
        data = yf.download(ticker, period="5y", progress=False)[["Close"]].dropna()
        
        if len(data) < WINDOW_SIZE:
            print(f"❌ Pas assez de données pour {ticker} (minimum {WINDOW_SIZE} jours requis)")
            return
        
        series = data.values
        current_price = series[-1][0]
        print(f"✓ {len(series)} jours de données récupérés")
        print()
        
        # ===== Chargement du modèle =====
        print("🧠 Chargement du modèle LSTM...")
        model, scaler = load_model_and_scaler(ticker)
        print("✓ Modèle chargé avec succès")
        print()
        
        # ===== Prédiction =====
        print(f"🔮 Génération des prédictions pour {horizon} jour(s)...")
        predictions = predict_future(model, scaler, series, horizon)
        print("✓ Prédictions générées")
        print()
        
        # ===== AGENT 2 : Interprétation =====
        agent2 = Agent2_Advisor()
        report = agent2.interpret(
            ticker, action_name, current_price, predictions, horizon
        )
        
        print(report)
        
    except FileNotFoundError as e:
        print(f"❌ Erreur : {e}")
        print("💡 Assurez-vous d'avoir entraîné le modèle pour cette action")
    except Exception as e:
        print(f"❌ Erreur inattendue : {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()


# =============================
# Tests
# =============================
if __name__ == "__main__":
    print("\n" + "🧪 MODE TEST" + "\n")
    
    # Test 1 : Requête simple
    print("\n--- Test 1 : Requête simple ---")
    run_agents_pipeline("Prédit le prix de Tesla dans 7 jours")
    
    # Test 2 : Requête avec semaines
    print("\n\n--- Test 2 : Requête avec semaines ---")
    run_agents_pipeline("Quelle sera la valeur d'Apple dans 2 semaines ?")
    
    # Test 3 : Requête imprécise
    print("\n\n--- Test 3 : Requête imprécise ---")
    run_agents_pipeline("Dis-moi ce qui va se passer avec Microsoft")
    
    # Test 4 : Action non identifiée
    print("\n\n--- Test 4 : Action non identifiée ---")
    run_agents_pipeline("Prédit Bitcoin dans 5 jours")