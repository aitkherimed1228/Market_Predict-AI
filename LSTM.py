# ================================
# Entraînement du modèle LSTM
# ================================
# Cette entité gère :
# - Récupération des données via yfinance
# - Prétraitement (scaling, séquences)
# - Entraînement du modèle LSTM
# - Sauvegarde du modèle et du scaler

import yfinance as yf
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping
import joblib
import os

# -----------------------------
# Paramètres
# -----------------------------
# Liste d'actions (extensible à toute action disponible dans yfinance)
TICKERS = ["AAPL", "TSLA", "MSFT", "NVDA", "AMZN", "GOOGL"]
PERIOD = "5y"           # Plus d'historique = meilleure généralisation
WINDOW_SIZE = 60
EPOCHS = 30
BATCH_SIZE = 32
MODEL_DIR = "models/"
SCALER_DIR = "scalers/"

# Création des répertoires si nécessaires
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(SCALER_DIR, exist_ok=True)

# -----------------------------
# Récupération des données
# -----------------------------
def load_data(ticker, period):
    """Télécharge les données historiques d'une action"""
    data = yf.download(ticker, period=period)
    data = data[["Close"]]
    data.dropna(inplace=True)
    return data

# -----------------------------
# Création des séquences
# -----------------------------
def create_sequences(data, window):
    """Crée des séquences pour l'apprentissage supervisé"""
    X, y = [], []
    for i in range(window, len(data)):
        X.append(data[i-window:i, 0])
        y.append(data[i, 0])
    return np.array(X), np.array(y)

# -----------------------------
# Prétraitement
# -----------------------------
def preprocess(series, window):
    """Normalise les données et crée les séquences d'entraînement"""
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(series)
    X, y = create_sequences(scaled, window)
    X = X.reshape((X.shape[0], X.shape[1], 1))
    return X, y, scaler

# -----------------------------
# Construction du modèle
# -----------------------------
def build_model(input_shape):
    """Construit l'architecture du modèle LSTM"""
    model = Sequential()
    model.add(LSTM(64, return_sequences=True, input_shape=input_shape))
    model.add(LSTM(32, return_sequences=False))
    model.add(Dense(1))
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model

# -----------------------------
# Entraînement
# -----------------------------
def train_model(model, X, y, epochs, batch_size):
    """Entraîne le modèle avec early stopping"""
    early_stop = EarlyStopping(
        monitor="val_loss", 
        patience=5, 
        restore_best_weights=True,
        verbose=1
    )
    history = model.fit(
        X, y,
        validation_split=0.2,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop],
        verbose=1
    )
    return model, history

# -----------------------------
# Sauvegarde
# -----------------------------
def save_artifacts(model, scaler, model_path, scaler_path):
    """Sauvegarde le modèle entraîné et le scaler"""
    model.save(model_path)
    joblib.dump(scaler, scaler_path)
    print(f"✓ Modèle sauvegardé dans : {model_path}")
    print(f"✓ Scaler sauvegardé dans : {scaler_path}")

# -----------------------------
# Pipeline principal
# -----------------------------
def main():
    """Entraîne un modèle LSTM pour chaque ticker de la liste"""
    print("=" * 50)
    print("DÉBUT DE L'ENTRAÎNEMENT DES MODÈLES LSTM")
    print("=" * 50)
    
    for ticker in TICKERS:
        print(f"\n{'=' * 50}")
        print(f"Entraînement pour : {ticker}")
        print(f"{'=' * 50}")

        try:
            # Téléchargement des données
            print(f"📊 Téléchargement des données pour {ticker}...")
            data = load_data(ticker, PERIOD)
            series = data.values
            print(f"✓ {len(series)} points de données récupérés")

            # Prétraitement
            print("🔧 Prétraitement des données...")
            X, y, scaler = preprocess(series, WINDOW_SIZE)
            print(f"✓ {X.shape[0]} séquences créées")

            # Construction du modèle
            print("🏗️  Construction du modèle LSTM...")
            model = build_model((X.shape[1], 1))
            print(f"✓ Modèle construit avec {model.count_params()} paramètres")

            # Entraînement
            print("🚀 Entraînement du modèle...")
            model, history = train_model(model, X, y, EPOCHS, BATCH_SIZE)
            final_loss = history.history['loss'][-1]
            final_val_loss = history.history['val_loss'][-1]
            print(f"✓ Entraînement terminé - Loss: {final_loss:.6f}, Val Loss: {final_val_loss:.6f}")

            # Sauvegarde
            print("💾 Sauvegarde des artefacts...")
            model_path = os.path.join(MODEL_DIR, f"lstm_{ticker}.h5")
            scaler_path = os.path.join(SCALER_DIR, f"scaler_{ticker}.save")
            save_artifacts(model, scaler, model_path, scaler_path)

        except Exception as e:
            print(f"❌ Erreur lors de l'entraînement de {ticker}: {str(e)}")
            continue

    print("\n" + "=" * 50)
    print("✅ TOUS LES MODÈLES ONT ÉTÉ ENTRAÎNÉS AVEC SUCCÈS")
    print("=" * 50)

# -----------------------------
# Lancement
# -----------------------------
if __name__ == "__main__":
    main()
    