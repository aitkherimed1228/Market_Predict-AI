"""
Script principal pour orchestrer les agents et le workflow
"""
import asyncio
import argparse
import logging
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT_DIR))

from config.config import LOG_CONFIG, DATA_DIR, MODELS_DIR, TRAINING_CONFIG
from src.agents.prediction_agent import PredictionAgent
from src.agents.reasoning_agent import ReasoningAgent
from src.utils.drift_monitor import DriftMonitor


# Configuration du logging
logging.basicConfig(
    level=LOG_CONFIG['level'],
    format=LOG_CONFIG['format']
)
logger = logging.getLogger(__name__)


class TraderAssistant:
    """
    Classe principale orchestrant les deux agents
    """
    
    def __init__(self):
        """Initialiser le trader assistant"""
        self.prediction_agent = PredictionAgent()
        self.reasoning_agent = ReasoningAgent()
        self.drift_monitor = DriftMonitor()
        logger.info("Trader Assistant initialisé")
    
    async def train_model(self, ticker: str, epochs: int = None, 
                         batch_size: int = None) -> dict:
        """
        Entraîner un nouveau modèle
        
        Args:
            ticker: Symbole de l'action
            epochs: Nombre d'epochs (optionnel)
            batch_size: Taille du batch (optionnel)
            
        Returns:
            Métriques d'entraînement
        """
        logger.info(f"Début de l'entraînement pour {ticker}")
        
        epochs = epochs or TRAINING_CONFIG['epochs']
        batch_size = batch_size or TRAINING_CONFIG['batch_size']
        
        # Entraîner le modèle
        metrics = self.prediction_agent.train(
            ticker=ticker,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=TRAINING_CONFIG['learning_rate']
        )
        
        # Sauvegarder le modèle
        self.prediction_agent.save_model(ticker)
        
        logger.info(f"Entraînement terminé - R²: {metrics['test_r2']:.4f}")
        
        return metrics
    
    async def predict_and_analyze(self, ticker: str, days_ahead: int = 1) -> dict:
        """
        Faire une prédiction et l'analyser
        
        Args:
            ticker: Symbole de l'action
            days_ahead: Nombre de jours à prédire
            
        Returns:
            Résultats complets avec analyse
        """
        logger.info(f"Génération de prédictions pour {ticker}")
        
        # Charger le modèle si nécessaire
        if self.prediction_agent.model is None:
            logger.info(f"Chargement du modèle pour {ticker}")
            self.prediction_agent.load_model(ticker)
        
        # Obtenir les prédictions (Agent 1)
        predictions = self.prediction_agent.predict_next_day(ticker, days_ahead)
        
        # Récupérer les données historiques pour l'analyse
        historical_data = self.prediction_agent.fetch_stock_data(ticker, period='3mo')
        historical_data = self.prediction_agent.clean_data(historical_data)
        historical_data = self.prediction_agent.add_technical_indicators(historical_data)
        
        # Analyser les prédictions (Agent 2)
        logger.info("Analyse des prédictions par l'agent de raisonnement")
        analysis = await self.reasoning_agent.analyze_prediction(
            predictions, 
            historical_data
        )
        
        # Générer un rapport
        report = self.reasoning_agent.generate_report(predictions, analysis)
        
        result = {
            'predictions': predictions,
            'analysis': analysis,
            'report': report
        }
        
        logger.info("Prédiction et analyse terminées")
        
        return result
    
    async def monitor_drift(self, ticker: str) -> dict:
        """
        Surveiller la dérive des données
        
        Args:
            ticker: Symbole de l'action
            
        Returns:
            Résultats de la surveillance
        """
        logger.info(f"Surveillance de la dérive pour {ticker}")
        
        # Charger les données de référence
        self.drift_monitor.load_reference_data(ticker)
        
        # Récupérer les données actuelles
        current_data = self.prediction_agent.fetch_stock_data(ticker, period='1mo')
        current_data = self.prediction_agent.clean_data(current_data)
        current_data = self.prediction_agent.add_technical_indicators(current_data)
        
        # Détecter la dérive
        drift_results = self.drift_monitor.detect_drift(current_data)
        
        # Générer un rapport
        report = self.drift_monitor.generate_monitoring_report(ticker, drift_results)
        
        # Sauvegarder les logs
        self.drift_monitor.save_monitoring_log(ticker, drift_results)
        
        logger.info(f"Surveillance terminée - Dérive détectée: {drift_results['drift_detected']}")
        
        return {
            'drift_results': drift_results,
            'report': report
        }
    
    async def get_stock_info(self, ticker: str) -> dict:
        """
        Obtenir des informations complètes sur une action
        
        Args:
            ticker: Symbole de l'action
            
        Returns:
            Informations contextuelles
        """
        logger.info(f"Récupération d'informations pour {ticker}")
        
        # Obtenir le contexte de l'agent de raisonnement
        context = await self.reasoning_agent.get_stock_context(ticker)
        
        # Ajouter des statistiques récentes
        try:
            df = self.prediction_agent.fetch_stock_data(ticker, period='1mo')
            df = self.prediction_agent.clean_data(df)
            
            stats = {
                'current_price': float(df['Close'].iloc[-1]),
                'change_1m': float((df['Close'].iloc[-1] - df['Close'].iloc[0]) / df['Close'].iloc[0] * 100),
                'high_1m': float(df['High'].max()),
                'low_1m': float(df['Low'].min()),
                'avg_volume': float(df['Volume'].mean())
            }
            
            context['recent_stats'] = stats
            
        except Exception as e:
            logger.warning(f"Impossible de récupérer les statistiques: {str(e)}")
        
        return context
    
    async def full_analysis(self, ticker: str, days_ahead: int = 5) -> dict:
        """
        Analyse complète : entraînement, prédiction, analyse et surveillance
        
        Args:
            ticker: Symbole de l'action
            days_ahead: Nombre de jours à prédire
            
        Returns:
            Résultats complets
        """
        logger.info(f"Début de l'analyse complète pour {ticker}")
        
        results = {}
        
        # 1. Entraîner le modèle
        logger.info("Étape 1/4: Entraînement du modèle")
        training_metrics = await self.train_model(ticker)
        results['training'] = training_metrics
        
        # 2. Faire des prédictions et analyser
        logger.info("Étape 2/4: Prédiction et analyse")
        prediction_results = await self.predict_and_analyze(ticker, days_ahead)
        results['predictions'] = prediction_results
        
        # 3. Surveiller la dérive
        logger.info("Étape 3/4: Surveillance de la dérive")
        monitoring_results = await self.monitor_drift(ticker)
        results['monitoring'] = monitoring_results
        
        # 4. Obtenir le contexte
        logger.info("Étape 4/4: Récupération du contexte")
        context = await self.get_stock_info(ticker)
        results['context'] = context
        
        logger.info("Analyse complète terminée")
        
        return results


async def main():
    """Fonction principale"""
    parser = argparse.ArgumentParser(description='Trader Assistant - Système de prédiction boursière')
    parser.add_argument('action', choices=['train', 'predict', 'monitor', 'info', 'full'],
                       help='Action à exécuter')
    parser.add_argument('--ticker', '-t', required=True, help='Symbole de l\'action (ex: AAPL)')
    parser.add_argument('--days', '-d', type=int, default=5, 
                       help='Nombre de jours à prédire (défaut: 5)')
    parser.add_argument('--epochs', '-e', type=int, 
                       help='Nombre d\'epochs pour l\'entraînement')
    parser.add_argument('--output', '-o', help='Fichier de sortie pour le rapport')
    
    args = parser.parse_args()
    
    # Initialiser le trader assistant
    assistant = TraderAssistant()
    
    try:
        if args.action == 'train':
            # Entraîner un modèle
            results = await assistant.train_model(args.ticker, epochs=args.epochs)
            print(f"\n✅ Entraînement terminé!")
            print(f"R² Score: {results['test_r2']:.4f}")
            print(f"MAE: {results['test_mae']:.4f}")
            
        elif args.action == 'predict':
            # Faire des prédictions
            results = await assistant.predict_and_analyze(args.ticker, args.days)
            
            print(f"\n📊 Prédictions pour {args.ticker}:\n")
            print(results['report'])
            
            # Sauvegarder le rapport si demandé
            if args.output:
                output_path = Path(args.output)
                output_path.write_text(results['report'])
                print(f"\n✅ Rapport sauvegardé: {output_path}")
            
        elif args.action == 'monitor':
            # Surveiller la dérive
            results = await assistant.monitor_drift(args.ticker)
            
            print(f"\n🔍 Surveillance de {args.ticker}:\n")
            print(results['report'])
            
        elif args.action == 'info':
            # Obtenir des informations
            results = await assistant.get_stock_info(args.ticker)
            
            print(f"\nℹ️  Informations sur {args.ticker}:\n")
            print(results['context'])
            
            if 'recent_stats' in results:
                stats = results['recent_stats']
                print(f"\n📈 Statistiques récentes:")
                print(f"Prix actuel: ${stats['current_price']:.2f}")
                print(f"Variation 1 mois: {stats['change_1m']:+.2f}%")
                print(f"Plus haut: ${stats['high_1m']:.2f}")
                print(f"Plus bas: ${stats['low_1m']:.2f}")
            
        elif args.action == 'full':
            # Analyse complète
            print(f"\n🚀 Analyse complète de {args.ticker}...\n")
            results = await assistant.full_analysis(args.ticker, args.days)
            
            print("\n" + "="*60)
            print("ANALYSE COMPLÈTE TERMINÉE")
            print("="*60)
            
            print(f"\n📊 PRÉDICTIONS:\n")
            print(results['predictions']['report'])
            
            print(f"\n🔍 SURVEILLANCE:\n")
            print(results['monitoring']['report'])
            
            # Sauvegarder les résultats
            if args.output:
                import json
                output_path = Path(args.output)
                
                # Sauvegarder le rapport markdown
                report_path = output_path.with_suffix('.md')
                combined_report = f"{results['predictions']['report']}\n\n{results['monitoring']['report']}"
                report_path.write_text(combined_report)
                
                # Sauvegarder les données JSON
                json_path = output_path.with_suffix('.json')
                # Retirer les éléments non sérialisables
                json_results = {
                    'ticker': args.ticker,
                    'predictions': results['predictions']['predictions'],
                    'training_metrics': {
                        'test_r2': results['training']['test_r2'],
                        'test_mae': results['training']['test_mae'],
                        'test_mse': results['training']['test_mse']
                    },
                    'drift': results['monitoring']['drift_results']
                }
                json_path.write_text(json.dumps(json_results, indent=2))
                
                print(f"\n✅ Rapports sauvegardés:")
                print(f"  - {report_path}")
                print(f"  - {json_path}")
    
    except Exception as e:
        logger.error(f"Erreur: {str(e)}", exc_info=True)
        print(f"\n❌ Erreur: {str(e)}")
        return 1
    
    return 0


if __name__ == '__main__':
    exit_code = asyncio.run(main())
    sys.exit(exit_code)