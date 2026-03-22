"""
Script de test rapide pour vérifier l'installation et le fonctionnement
"""
import sys
from pathlib import Path

# Ajouter le répertoire parent au path
sys.path.append(str(Path(__file__).parent))

def test_imports():
    """Tester que tous les modules peuvent être importés"""
    print("🧪 Test des imports...")
    
    try:
        import torch
        print("  ✅ PyTorch")
    except ImportError as e:
        print(f"  ❌ PyTorch: {e}")
        return False
    
    try:
        import pandas
        print("  ✅ Pandas")
    except ImportError as e:
        print(f"  ❌ Pandas: {e}")
        return False
    
    try:
        import yfinance
        print("  ✅ yfinance")
    except ImportError as e:
        print(f"  ❌ yfinance: {e}")
        return False
    
    try:
        from config.config import LSTM_CONFIG
        print("  ✅ Configuration")
    except ImportError as e:
        print(f"  ❌ Configuration: {e}")
        return False
    
    try:
        from src.core.lstm_model import LSTMPredictor
        print("  ✅ Modèle LSTM")
    except ImportError as e:
        print(f"  ❌ Modèle LSTM: {e}")
        return False
    
    try:
        from src.agents.prediction_agent import PredictionAgent
        print("  ✅ Agent de Prédiction")
    except ImportError as e:
        print(f"  ❌ Agent de Prédiction: {e}")
        return False
    
    try:
        from src.agents.reasoning_agent import ReasoningAgent
        print("  ✅ Agent de Raisonnement")
    except ImportError as e:
        print(f"  ❌ Agent de Raisonnement: {e}")
        return False
    
    try:
        from src.utils.drift_monitor import DriftMonitor
        print("  ✅ Moniteur de Dérive")
    except ImportError as e:
        print(f"  ❌ Moniteur de Dérive: {e}")
        return False
    
    return True


def test_data_download():
    """Tester le téléchargement de données"""
    print("\n🧪 Test du téléchargement de données...")
    
    try:
        from src.agents.prediction_agent import PredictionAgent
        
        agent = PredictionAgent()
        df = agent.fetch_stock_data('AAPL', period='1mo')
        
        if df.empty:
            print("  ❌ Aucune donnée téléchargée")
            return False
        
        print(f"  ✅ Données téléchargées: {len(df)} lignes")
        return True
        
    except Exception as e:
        print(f"  ❌ Erreur: {e}")
        return False


def test_data_processing():
    """Tester le traitement des données"""
    print("\n🧪 Test du traitement de données...")
    
    try:
        from src.agents.prediction_agent import PredictionAgent
        
        agent = PredictionAgent()
        df = agent.fetch_stock_data('AAPL', period='1mo')
        df_clean = agent.clean_data(df)
        df_processed = agent.add_technical_indicators(df_clean)
        
        # Vérifier que les indicateurs ont été ajoutés
        expected_cols = ['MA_7', 'MA_21', 'RSI', 'MACD', 'Volatility']
        missing_cols = [col for col in expected_cols if col not in df_processed.columns]
        
        if missing_cols:
            print(f"  ❌ Colonnes manquantes: {missing_cols}")
            return False
        
        print(f"  ✅ Données traitées: {df_processed.shape}")
        print(f"  ✅ Indicateurs techniques ajoutés")
        return True
        
    except Exception as e:
        print(f"  ❌ Erreur: {e}")
        return False


def test_model_creation():
    """Tester la création du modèle"""
    print("\n🧪 Test de création du modèle...")
    
    try:
        import torch
        from src.core.lstm_model import LSTMPredictor
        from config.config import LSTM_CONFIG
        
        model = LSTMPredictor(
            input_dim=10,
            hidden_dim=LSTM_CONFIG['hidden_dim'],
            num_layers=LSTM_CONFIG['num_layers'],
            dropout=LSTM_CONFIG['dropout']
        )
        
        # Test forward pass
        x = torch.randn(1, 60, 10)  # batch_size=1, seq_len=60, features=10
        output = model(x)
        
        if output.shape != (1, 1):
            print(f"  ❌ Mauvaise forme de sortie: {output.shape}")
            return False
        
        print(f"  ✅ Modèle créé avec succès")
        print(f"  ✅ Forward pass réussi: {output.shape}")
        return True
        
    except Exception as e:
        print(f"  ❌ Erreur: {e}")
        return False


def test_directories():
    """Tester que tous les dossiers existent"""
    print("\n🧪 Test de la structure des dossiers...")
    
    required_dirs = [
        'config',
        'src/core',
        'src/agents',
        'src/utils',
        'data',
        'models',
        'notebooks'
    ]
    
    all_exist = True
    for dir_path in required_dirs:
        path = Path(dir_path)
        if path.exists():
            print(f"  ✅ {dir_path}")
        else:
            print(f"  ❌ {dir_path} manquant")
            all_exist = False
    
    return all_exist


def main():
    """Fonction principale de test"""
    print("="*60)
    print("🚀 TRADER ASSISTANT - Tests de Vérification")
    print("="*60)
    
    tests = [
        ("Structure des dossiers", test_directories),
        ("Imports des modules", test_imports),
        ("Téléchargement de données", test_data_download),
        ("Traitement de données", test_data_processing),
        ("Création du modèle", test_model_creation),
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"\n❌ Erreur inattendue dans {test_name}: {e}")
            results.append((test_name, False))
    
    # Résumé
    print("\n" + "="*60)
    print("📊 RÉSUMÉ DES TESTS")
    print("="*60)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status}: {test_name}")
    
    print("\n" + "="*60)
    print(f"Résultat: {passed}/{total} tests réussis")
    
    if passed == total:
        print("✅ Tous les tests sont passés! Le système est prêt à être utilisé.")
        print("\n🎯 Prochaine étape: Lancez votre première analyse avec:")
        print("   python main.py train --ticker AAPL")
        return 0
    else:
        print("❌ Certains tests ont échoué. Vérifiez les erreurs ci-dessus.")
        print("\n💡 Suggestions:")
        print("   - Vérifiez que toutes les dépendances sont installées: pip install -r requirements.txt")
        print("   - Vérifiez votre connexion internet pour yfinance")
        return 1


if __name__ == '__main__':
    sys.exit(main())