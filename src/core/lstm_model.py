"""
Modèle LSTM pour la prédiction de prix d'actions
"""
import torch
import torch.nn as nn
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from typing import Tuple, Optional
import pickle


class LSTMPredictor(nn.Module):
    """
    Modèle LSTM pour prédire les prix d'actions
    """
    
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, 
                 output_dim: int = 1, dropout: float = 0.2):
        """
        Args:
            input_dim: Nombre de features en entrée
            hidden_dim: Dimension de la couche cachée
            num_layers: Nombre de couches LSTM
            output_dim: Dimension de sortie (1 pour prix)
            dropout: Taux de dropout
        """
        super(LSTMPredictor, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Couches LSTM
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        # Dropout supplémentaire
        self.dropout = nn.Dropout(dropout)
        
        # Couche fully connected pour la sortie
        self.fc = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Tensor de shape (batch_size, seq_len, input_dim)
            
        Returns:
            Tensor de shape (batch_size, output_dim)
        """
        # LSTM forward
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # Prendre la sortie du dernier timestep
        last_output = lstm_out[:, -1, :]
        
        # Dropout et fully connected
        out = self.dropout(last_output)
        out = self.fc(out)
        
        return out
    
    def predict(self, x: torch.Tensor, device: str = 'cpu') -> np.ndarray:
        """
        Faire une prédiction
        
        Args:
            x: Tensor d'entrée
            device: Device pour le calcul
            
        Returns:
            Prédictions sous forme de numpy array
        """
        self.eval()
        with torch.no_grad():
            x = x.to(device)
            predictions = self.forward(x)
            return predictions.cpu().numpy()


class StockDataProcessor:
    """
    Classe pour traiter les données d'actions
    """
    
    def __init__(self, seq_len: int = 60):
        """
        Args:
            seq_len: Longueur de la séquence pour l'entraînement
        """
        self.seq_len = seq_len
        self.scaler = MinMaxScaler()
        self.feature_names = None
        
    def prepare_data(self, df, target_col: str = 'Close') -> Tuple[np.ndarray, np.ndarray]:
        """
        Préparer les données pour l'entraînement
        
        Args:
            df: DataFrame avec les données
            target_col: Colonne à prédire
            
        Returns:
            Tuple (X, y) pour l'entraînement
        """
        # Sauvegarder les noms de colonnes
        self.feature_names = df.columns.tolist()
        
        # Normaliser les données
        scaled_data = self.scaler.fit_transform(df.values)
        
        X, y = [], []
        
        # Créer les séquences
        for i in range(self.seq_len, len(scaled_data)):
            X.append(scaled_data[i-self.seq_len:i])
            # Target = prix de clôture du jour suivant
            target_idx = df.columns.get_loc(target_col)
            y.append(scaled_data[i, target_idx])
            
        return np.array(X), np.array(y)
    
    def inverse_transform_predictions(self, predictions: np.ndarray, 
                                     target_col: str = 'Close') -> np.ndarray:
        """
        Dénormaliser les prédictions
        
        Args:
            predictions: Prédictions normalisées
            target_col: Colonne cible
            
        Returns:
            Prédictions dénormalisées
        """
        # Créer un array de la bonne forme
        dummy = np.zeros((len(predictions), len(self.feature_names)))
        target_idx = self.feature_names.index(target_col)
        dummy[:, target_idx] = predictions.flatten()
        
        # Dénormaliser
        denormalized = self.scaler.inverse_transform(dummy)
        
        return denormalized[:, target_idx]
    
    def save_scaler(self, filepath: str):
        """Sauvegarder le scaler"""
        with open(filepath, 'wb') as f:
            pickle.dump({
                'scaler': self.scaler,
                'feature_names': self.feature_names,
                'seq_len': self.seq_len
            }, f)
    
    def load_scaler(self, filepath: str):
        """Charger le scaler"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.scaler = data['scaler']
            self.feature_names = data['feature_names']
            self.seq_len = data['seq_len']


def train_model(model: LSTMPredictor, train_loader, val_loader, 
                epochs: int, learning_rate: float, device: str = 'cpu',
                patience: int = 15) -> dict:
    """
    Entraîner le modèle LSTM
    
    Args:
        model: Modèle à entraîner
        train_loader: DataLoader d'entraînement
        val_loader: DataLoader de validation
        epochs: Nombre d'epochs
        learning_rate: Taux d'apprentissage
        device: Device pour l'entraînement
        patience: Patience pour early stopping
        
    Returns:
        Dictionnaire avec l'historique d'entraînement
    """
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    
    history = {'train_loss': [], 'val_loss': []}
    best_val_loss = float('inf')
    patience_counter = 0
    
    for epoch in range(epochs):
        # Phase d'entraînement
        model.train()
        train_loss = 0
        
        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)
            
            # Forward pass
            outputs = model(batch_X)
            loss = criterion(outputs.squeeze(), batch_y)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        avg_train_loss = train_loss / len(train_loader)
        
        # Phase de validation
        model.eval()
        val_loss = 0
        
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X = batch_X.to(device)
                batch_y = batch_y.to(device)
                
                outputs = model(batch_X)
                loss = criterion(outputs.squeeze(), batch_y)
                val_loss += loss.item()
        
        avg_val_loss = val_loss / len(val_loader)
        
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        
        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {avg_train_loss:.6f} - Val Loss: {avg_val_loss:.6f}")
        
        # Early stopping
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
        else:
            patience_counter += 1
            
        if patience_counter >= patience:
            print(f"Early stopping à l'epoch {epoch+1}")
            break
    
    return history