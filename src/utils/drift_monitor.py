"""
Module de surveillance de la dérive des données avec Evidently AI
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Optional
import logging
from datetime import datetime
import json

try:
    from evidently import ColumnMapping
    from evidently.report import Report
    from evidently.metric_preset import DataDriftPreset, DataQualityPreset
    from evidently.test_suite import TestSuite
    from evidently.tests import TestNumberOfDriftedColumns
    EVIDENTLY_AVAILABLE = True
except ImportError:
    EVIDENTLY_AVAILABLE = False
    logging.warning("Evidently AI n'est pas installé. Fonctionnalités de monitoring limitées.")

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from config.config import DATA_DIR, MONITORING_CONFIG


class DriftMonitor:
    """
    Classe pour surveiller la dérive des données (data drift)
    et la qualité des prédictions
    """
    
    def __init__(self, reference_data: Optional[pd.DataFrame] = None):
        """
        Args:
            reference_data: Données de référence pour la comparaison
        """
        self.logger = logging.getLogger(__name__)
        self.reference_data = reference_data
        self.drift_threshold = MONITORING_CONFIG['drift_threshold']
        
        if not EVIDENTLY_AVAILABLE:
            self.logger.warning("Evidently AI non disponible. Installation recommandée: pip install evidently")
    
    def set_reference_data(self, df: pd.DataFrame):
        """Définir les données de référence"""
        self.reference_data = df.copy()
        self.logger.info(f"Données de référence définies: {len(df)} lignes")
    
    def load_reference_data(self, ticker: str):
        """Charger les données de référence depuis un fichier"""
        ref_path = DATA_DIR / f"{ticker}_reference.csv"
        
        if not ref_path.exists():
            raise FileNotFoundError(f"Données de référence introuvables: {ref_path}")
        
        self.reference_data = pd.read_csv(ref_path, index_col=0, parse_dates=True)
        self.logger.info(f"Données de référence chargées: {len(self.reference_data)} lignes")
    
    def detect_drift(self, current_data: pd.DataFrame, 
                    save_report: bool = True) -> Dict:
        """
        Détecter la dérive des données
        
        Args:
            current_data: Données actuelles à comparer
            save_report: Sauvegarder le rapport HTML
            
        Returns:
            Dictionnaire avec les résultats de la détection
        """
        if self.reference_data is None:
            raise ValueError("Données de référence non définies")
        
        if not EVIDENTLY_AVAILABLE:
            return self._simple_drift_detection(current_data)
        
        try:
            # Créer le rapport de dérive
            report = Report(metrics=[
                DataDriftPreset(),
                DataQualityPreset()
            ])
            
            report.run(
                reference_data=self.reference_data,
                current_data=current_data
            )
            
            # Extraire les résultats
            drift_results = report.as_dict()
            
            # Analyser les résultats
            drift_detected = self._analyze_drift_results(drift_results)
            
            # Sauvegarder le rapport
            if save_report:
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                report_path = DATA_DIR / f"drift_report_{timestamp}.html"
                report.save_html(str(report_path))
                self.logger.info(f"Rapport de dérive sauvegardé: {report_path}")
            
            return {
                'drift_detected': drift_detected['has_drift'],
                'drifted_features': drift_detected['drifted_features'],
                'drift_score': drift_detected['drift_score'],
                'timestamp': datetime.now().isoformat(),
                'report_path': str(report_path) if save_report else None
            }
            
        except Exception as e:
            self.logger.error(f"Erreur lors de la détection de dérive: {str(e)}")
            return self._simple_drift_detection(current_data)
    
    def _analyze_drift_results(self, drift_results: Dict) -> Dict:
        """Analyser les résultats du rapport Evidently"""
        metrics = drift_results.get('metrics', [])
        
        drifted_features = []
        total_features = 0
        drift_scores = []
        
        for metric in metrics:
            if metric.get('metric') == 'DataDriftTable':
                result = metric.get('result', {})
                
                # Compter les features avec dérive
                drift_by_columns = result.get('drift_by_columns', {})
                for col, info in drift_by_columns.items():
                    total_features += 1
                    if info.get('drift_detected', False):
                        drifted_features.append(col)
                        drift_scores.append(info.get('drift_score', 0))
        
        has_drift = len(drifted_features) > 0
        avg_drift_score = np.mean(drift_scores) if drift_scores else 0
        
        return {
            'has_drift': has_drift,
            'drifted_features': drifted_features,
            'drift_score': float(avg_drift_score),
            'total_features': total_features
        }
    
    def _simple_drift_detection(self, current_data: pd.DataFrame) -> Dict:
        """
        Détection simple de dérive sans Evidently
        Basée sur des statistiques descriptives
        """
        if self.reference_data is None:
            return {
                'drift_detected': False,
                'drifted_features': [],
                'drift_score': 0.0,
                'method': 'simple',
                'timestamp': datetime.now().isoformat()
            }
        
        drifted_features = []
        drift_scores = []
        
        # Colonnes numériques communes
        numeric_cols = self.reference_data.select_dtypes(include=[np.number]).columns
        current_numeric_cols = current_data.select_dtypes(include=[np.number]).columns
        common_cols = list(set(numeric_cols) & set(current_numeric_cols))
        
        for col in common_cols:
            ref_mean = self.reference_data[col].mean()
            ref_std = self.reference_data[col].std()
            
            curr_mean = current_data[col].mean()
            
            # Calculer le z-score de la moyenne actuelle
            if ref_std > 0:
                z_score = abs((curr_mean - ref_mean) / ref_std)
                drift_scores.append(z_score)
                
                # Si z-score > 2, considérer comme dérive
                if z_score > 2:
                    drifted_features.append(col)
        
        avg_drift_score = np.mean(drift_scores) if drift_scores else 0
        
        return {
            'drift_detected': len(drifted_features) > 0,
            'drifted_features': drifted_features,
            'drift_score': float(avg_drift_score),
            'method': 'simple_zscore',
            'timestamp': datetime.now().isoformat()
        }
    
    def monitor_predictions(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
        """
        Surveiller la qualité des prédictions
        
        Args:
            y_true: Valeurs réelles
            y_pred: Valeurs prédites
            
        Returns:
            Dictionnaire avec les métriques de performance
        """
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
        
        mse = mean_squared_error(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_true, y_pred)
        
        # MAPE (Mean Absolute Percentage Error)
        mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        
        metrics = {
            'mse': float(mse),
            'mae': float(mae),
            'rmse': float(rmse),
            'r2': float(r2),
            'mape': float(mape),
            'timestamp': datetime.now().isoformat()
        }
        
        # Évaluer la qualité
        if r2 > 0.8:
            quality = 'Excellente'
        elif r2 > 0.6:
            quality = 'Bonne'
        elif r2 > 0.4:
            quality = 'Moyenne'
        else:
            quality = 'Faible'
        
        metrics['quality_assessment'] = quality
        
        self.logger.info(f"Qualité des prédictions: {quality} (R²={r2:.4f})")
        
        return metrics
    
    def generate_monitoring_report(self, ticker: str, 
                                  drift_results: Dict,
                                  prediction_metrics: Dict = None) -> str:
        """
        Générer un rapport de surveillance complet
        
        Args:
            ticker: Symbole de l'action
            drift_results: Résultats de la détection de dérive
            prediction_metrics: Métriques de prédiction optionnelles
            
        Returns:
            Rapport formaté en markdown
        """
        report = f"""# Rapport de Surveillance - {ticker}

## Date
{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Détection de Dérive

"""
        
        if drift_results.get('drift_detected', False):
            report += "⚠️ **DÉRIVE DÉTECTÉE**\n\n"
            report += f"- **Score de dérive**: {drift_results.get('drift_score', 0):.4f}\n"
            report += f"- **Features concernées**: {len(drift_results.get('drifted_features', []))}\n\n"
            
            if drift_results.get('drifted_features'):
                report += "### Features avec dérive:\n"
                for feature in drift_results['drifted_features']:
                    report += f"- {feature}\n"
        else:
            report += "✅ **AUCUNE DÉRIVE DÉTECTÉE**\n\n"
            report += "Les données actuelles sont cohérentes avec les données de référence.\n"
        
        report += "\n"
        
        # Ajouter les métriques de prédiction si disponibles
        if prediction_metrics:
            report += "## Qualité des Prédictions\n\n"
            report += f"- **R² Score**: {prediction_metrics.get('r2', 0):.4f}\n"
            report += f"- **MSE**: {prediction_metrics.get('mse', 0):.4f}\n"
            report += f"- **MAE**: {prediction_metrics.get('mae', 0):.4f}\n"
            report += f"- **RMSE**: {prediction_metrics.get('rmse', 0):.4f}\n"
            report += f"- **MAPE**: {prediction_metrics.get('mape', 0):.2f}%\n\n"
            report += f"**Évaluation**: {prediction_metrics.get('quality_assessment', 'N/A')}\n"
        
        report += "\n---\n"
        report += "*Ce rapport est généré automatiquement par le système de surveillance.*\n"
        
        return report
    
    def save_monitoring_log(self, ticker: str, data: Dict):
        """Sauvegarder les logs de monitoring"""
        log_path = DATA_DIR / f"{ticker}_monitoring_log.jsonl"
        
        with open(log_path, 'a') as f:
            f.write(json.dumps(data) + '\n')
        
        self.logger.info(f"Log de surveillance sauvegardé: {log_path}")