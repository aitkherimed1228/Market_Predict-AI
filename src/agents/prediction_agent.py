"""
Agent de Prédiction - Charge le modèle LSTM et génère des prédictions
"""
import torch
import pandas as pd
import yfinance as yf
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import logging
from datetime import datetime, timedelta

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from config.config import LSTM_CONFIG, YFINANCE_CONFIG, MODELS_DIR, DATA_DIR
from src.core.lstm_model import LSTMPredictor, StockDataProcessor


class PredictionAgent:
    """
    Agent responsable de l'extraction des données, du nettoyage,
    de l'entraînement et de la prédiction
    """
    
    def __init__(self, model_path: Optional[str] = None):
        """
        Args:
            model_path: Chemin vers un modèle pré-entraîné (optionnel)
        """
        self.logger = logging.getLogger(__name__)
        self.processor = StockDataProcessor(seq_len=LSTM_CONFIG['seq_len'])
        self.model = None
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        if model_path and Path(model_path).exists():
            self.load_model(model_path)
    
    def fetch_stock_data(self, ticker: str, period: str = None, 
                        interval: str = None) -> pd.DataFrame:
        """
        Récupérer les données d'une action depuis yfinance
        
        Args:
            ticker: Symbole de l'action (ex: 'AAPL', 'GOOGL')
            period: Période de données (ex: '1y', '2y', '5y')
            interval: Intervalle des données (ex: '1d', '1h')
            
        Returns:
            DataFrame avec les données de l'action
        """
        period = period or YFINANCE_CONFIG['default_period']
        interval = interval or YFINANCE_CONFIG['interval']
        
        self.logger.info(f"Téléchargement des données pour {ticker} (période: {period})")
        
        try:
            stock = yf.Ticker(ticker)
            df = stock.history(period=period, interval=interval)
            
            if df.empty:
                raise ValueError(f"Aucune donnée trouvée pour {ticker}")
            
            self.logger.info(f"Données téléchargées: {len(df)} lignes")
            return df
            
        except Exception as e:
            self.logger.error(f"Erreur lors du téléchargement: {str(e)}")
            raise
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Nettoyer et préparer les données
        
        Args:
            df: DataFrame brut
            
        Returns:
            DataFrame nettoyé
        """
        self.logger.info("Nettoyage des données...")
        
        # Supprimer les valeurs manquantes
        df = df.dropna()
        
        # Garder uniquement les colonnes importantes
        features = YFINANCE_CONFIG['features']
        df = df[features]
        
        # Supprimer les duplicates
        df = df[~df.index.duplicated(keep='first')]
        
        # Trier par date
        df = df.sort_index()
        
        self.logger.info(f"Données nettoyées: {len(df)} lignes restantes")
        
        return df
    
    def add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Ajouter des indicateurs techniques
        
        Args:
            df: DataFrame avec les données de base
            
        Returns:
            DataFrame avec indicateurs ajoutés
        """
        self.logger.info("Ajout d'indicateurs techniques...")
        
        # Moving Averages
        df['MA_7'] = df['Close'].rolling(window=7).mean()
        df['MA_21'] = df['Close'].rolling(window=21).mean()
        
        # Volatilité
        df['Volatility'] = df['Close'].rolling(window=21).std()
        
        # RSI (Relative Strength Index)
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        # MACD
        exp1 = df['Close'].ewm(span=12, adjust=False).mean()
        exp2 = df['Close'].ewm(span=26, adjust=False).mean()
        df['MACD'] = exp1 - exp2
        df['Signal_Line'] = df['MACD'].ewm(span=9, adjust=False).mean()
        
        # Supprimer les NaN créés par les calculs
        df = df.dropna()
        
        self.logger.info(f"Indicateurs ajoutés. Shape: {df.shape}")
        
        return df
    
    def prepare_training_data(self, df: pd.DataFrame, 
                            train_split: float = 0.8) -> Tuple:
        """
        Préparer les données pour l'entraînement
        
        Args:
            df: DataFrame nettoyé
            train_split: Proportion de données d'entraînement
            
        Returns:
            Tuple (X_train, y_train, X_val, y_val, X_test, y_test)
        """
        self.logger.info("Préparation des données d'entraînement...")
        
        # Créer les séquences
        X, y = self.processor.prepare_data(df)
        
        # Split train/val/test
        train_size = int(len(X) * train_split)
        val_size = int(len(X) * 0.1)
        
        X_train = X[:train_size]
        y_train = y[:train_size]
        
        X_val = X[train_size:train_size+val_size]
        y_val = y[train_size:train_size+val_size]
        
        X_test = X[train_size+val_size:]
        y_test = y[train_size+val_size:]
        
        self.logger.info(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
        
        return X_train, y_train, X_val, y_val, X_test, y_test
    
    def train(self, ticker: str, epochs: int = 100, 
              batch_size: int = 32, learning_rate: float = 0.001) -> Dict:
        """
        Entraîner le modèle sur les données d'une action
        
        Args:
            ticker: Symbole de l'action
            epochs: Nombre d'epochs
            batch_size: Taille du batch
            learning_rate: Taux d'apprentissage
            
        Returns:
            Dictionnaire avec les métriques d'entraînement
        """
        # Récupérer et préparer les données
        df = self.fetch_stock_data(ticker)
        df = self.clean_data(df)
        df = self.add_technical_indicators(df)
        
        # Sauvegarder les données de référence
        ref_data_path = DATA_DIR / f"{ticker}_reference.csv"
        df.to_csv(ref_data_path)
        self.logger.info(f"Données de référence sauvegardées: {ref_data_path}")
        
        # Préparer les données
        X_train, y_train, X_val, y_val, X_test, y_test = self.prepare_training_data(df)
        
        # Créer les DataLoaders
        from torch.utils.data import TensorDataset, DataLoader
        
        train_dataset = TensorDataset(
            torch.FloatTensor(X_train),
            torch.FloatTensor(y_train)
        )
        val_dataset = TensorDataset(
            torch.FloatTensor(X_val),
            torch.FloatTensor(y_val)
        )
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size)
        
        # Créer le modèle
        input_dim = X_train.shape[2]
        self.model = LSTMPredictor(
            input_dim=input_dim,
            hidden_dim=LSTM_CONFIG['hidden_dim'],
            num_layers=LSTM_CONFIG['num_layers'],
            dropout=LSTM_CONFIG['dropout']
        )
        
        # Entraîner
        from src.core.lstm_model import train_model
        history = train_model(
            self.model, train_loader, val_loader,
            epochs=epochs, learning_rate=learning_rate,
            device=self.device
        )
        
        # Évaluer sur le test set
        test_dataset = TensorDataset(
            torch.FloatTensor(X_test),
            torch.FloatTensor(y_test)
        )
        test_loader = DataLoader(test_dataset, batch_size=batch_size)
        
        self.model.eval()
        test_loss = 0
        predictions = []
        actuals = []
        
        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)
                
                outputs = self.model(batch_X)
                predictions.extend(outputs.cpu().numpy())
                actuals.extend(batch_y.cpu().numpy())
        
        # Dénormaliser les prédictions
        predictions = np.array(predictions)
        actuals = np.array(actuals)
        
        predictions_denorm = self.processor.inverse_transform_predictions(predictions)
        actuals_denorm = self.processor.inverse_transform_predictions(actuals)
        
        # Calculer les métriques
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
        
        mse = mean_squared_error(actuals_denorm, predictions_denorm)
        mae = mean_absolute_error(actuals_denorm, predictions_denorm)
        r2 = r2_score(actuals_denorm, predictions_denorm)
        
        metrics = {
            'history': history,
            'test_mse': mse,
            'test_mae': mae,
            'test_r2': r2,
            'ticker': ticker,
            'timestamp': datetime.now().isoformat()
        }
        
        self.logger.info(f"Entraînement terminé - MSE: {mse:.4f}, MAE: {mae:.4f}, R²: {r2:.4f}")
        
        return metrics
    
    
    def predict(self, ticker: str, horizon: int = 7) -> Dict:
        """
        Méthode unifiée pour la prédiction (compatible avec l'UI).
        Gère automatiquement le chargement ou l'entraînement du modèle.
        """
        # Tenter de charger le modèle existant
        try:
            if self.model is None:
                try:
                    self.load_model(ticker)
                except FileNotFoundError:
                    self.logger.info(f"Modèle non trouvé pour {ticker}, démarrage de l'entraînement...")
                    # Entraînement rapide pour la démo
                    self.train(ticker, epochs=10, batch_size=32)
        except Exception as e:
            self.logger.error(f"Erreur lors de l'initialisation du modèle: {str(e)}")
            raise

        return self.predict_next_day(ticker, days_ahead=horizon)

    def predict_next_day(self, ticker: str, days_ahead: int = 1) -> Dict:
        """
        Prédire le prix pour les prochains jours
        
        Args:
            ticker: Symbole de l'action
            days_ahead: Nombre de jours à prédire
            
        Returns:
            Dictionnaire avec les prédictions
        """
        if self.model is None:
            raise ValueError("Le modèle n'est pas chargé. Entraînez d'abord le modèle.")
        
        # Récupérer les données récentes
        df = self.fetch_stock_data(ticker, period='3mo')
        df = self.clean_data(df)
        df = self.add_technical_indicators(df)
        
        # Préparer la dernière séquence
        scaled_data = self.processor.scaler.transform(df.values)
        last_sequence = scaled_data[-LSTM_CONFIG['seq_len']:]
        
        predictions = []
        current_sequence = last_sequence.copy()
        
        self.model.eval()
        with torch.no_grad():
            for _ in range(days_ahead):
                # Prédire
                x = torch.FloatTensor(current_sequence).unsqueeze(0).to(self.device)
                pred = self.model(x).cpu().numpy()[0]
                predictions.append(pred)
                
                # Mettre à jour la séquence (pour prédictions multi-jours)
                # Utiliser la prédiction comme nouvelle valeur de Close
                new_row = current_sequence[-1].copy()
                close_idx = df.columns.get_loc('Close')
                new_row[close_idx] = pred[0]
                
                current_sequence = np.vstack([current_sequence[1:], new_row])
        
        # Dénormaliser
        predictions = np.array(predictions)
        predictions_denorm = self.processor.inverse_transform_predictions(predictions)
        
        # Créer le résultat
        last_date = df.index[-1]
        prediction_dates = [last_date + timedelta(days=i+1) for i in range(days_ahead)]
        
        # Extraire l'historique récent (ex: 90 derniers jours) pour la visualisation
        history_df = df.tail(90)
        history_dates = [d.strftime('%Y-%m-%d') for d in history_df.index]
        history_prices = history_df['Close'].tolist()

        result = {
            'ticker': ticker,
            'last_known_price': float(df['Close'].iloc[-1]),
            'history': {
                'dates': history_dates,
                'prices': history_prices
            },
            'predictions': [
                {
                    'date': date.strftime('%Y-%m-%d'),
                    'predicted_price': float(price)
                }
                for date, price in zip(prediction_dates, predictions_denorm)
            ],
            'timestamp': datetime.now().isoformat()
        }
        
        return result
    
    def save_model(self, ticker: str):
        """Sauvegarder le modèle et le processeur"""
        if self.model is None:
            raise ValueError("Aucun modèle à sauvegarder")
        
        model_path = MODELS_DIR / f"{ticker}_lstm_model.pth"
        scaler_path = MODELS_DIR / f"{ticker}_scaler.pkl"
        
        torch.save(self.model.state_dict(), model_path)
        self.processor.save_scaler(scaler_path)
        
        self.logger.info(f"Modèle sauvegardé: {model_path}")
        self.logger.info(f"Scaler sauvegardé: {scaler_path}")
    
    def load_model(self, ticker: str):
        """Charger un modèle pré-entraîné"""
        model_path = MODELS_DIR / f"{ticker}_lstm_model.pth"
        scaler_path = MODELS_DIR / f"{ticker}_scaler.pkl"
        
        if not model_path.exists() or not scaler_path.exists():
            raise FileNotFoundError(f"Modèle ou scaler introuvable pour {ticker}")
        
        # Charger le scaler
        self.processor.load_scaler(scaler_path)
        
        # Créer et charger le modèle
        input_dim = len(self.processor.feature_names)
        self.model = LSTMPredictor(
            input_dim=input_dim,
            hidden_dim=LSTM_CONFIG['hidden_dim'],
            num_layers=LSTM_CONFIG['num_layers'],
            dropout=LSTM_CONFIG['dropout']
        )
        
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()
        
        self.logger.info(f"Modèle chargé depuis {model_path}")