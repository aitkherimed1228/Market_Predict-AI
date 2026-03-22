"""
Configuration centrale pour le projet Trader Assistant
"""
import os
from pathlib import Path

# Chemins
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

# Créer les dossiers s'ils n'existent pas
DATA_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

# Paramètres du modèle LSTM
LSTM_CONFIG = {
    "seq_len": 60,           # Nombre de jours pour la séquence d'entrée
    "hidden_dim": 128,       # Dimension de la couche cachée LSTM
    "num_layers": 2,         # Nombre de couches LSTM empilées
    "dropout": 0.2,          # Dropout pour la régularisation
    "output_dim": 1,         # Dimension de sortie (1 pour prédiction de prix)
}

# Paramètres d'entraînement
TRAINING_CONFIG = {
    "batch_size": 32,
    "learning_rate": 0.001,
    "epochs": 100,
    "train_split": 0.8,      # 80% pour l'entraînement
    "validation_split": 0.1, # 10% pour la validation
    "early_stopping_patience": 15,
}

# Paramètres de normalisation
NORMALIZATION = {
    "method": "minmax",  # Options: "minmax", "standard"
}

# Paramètres yfinance
YFINANCE_CONFIG = {
    "default_period": "2y",  # Période par défaut pour télécharger les données
    "interval": "1d",         # Intervalle des données (1d = journalier)
    "features": ["Open", "High", "Low", "Close", "Volume"],
}

# Paramètres de monitoring (Evidently AI)
MONITORING_CONFIG = {
    "drift_threshold": 0.05,  # Seuil pour détecter la dérive des données
    "reference_window": 30,   # Nombre de jours pour la fenêtre de référence
}

# Configuration de l'API Anthropic (pour l'agent de raisonnement)
ANTHROPIC_CONFIG = {
    "model": "claude-sonnet-4-20250514",
    "max_tokens": 1000,
    "temperature": 0.7,
}

# Configuration n8n
N8N_CONFIG = {
    "webhook_url": "http://localhost:5678/webhook/trading-assistant-mistral",
}

# Logging professionnel
LOG_CONFIG = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "standard": {
            "format": "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            "datefmt": "%Y-%m-%d %H:%M:%S"
        },
    },
    "handlers": {
        "console": {
            "level": "INFO",
            "class": "logging.StreamHandler",
            "formatter": "standard",
            "stream": "ext://sys.stdout"
        },
        "file": {
            "level": "DEBUG",
            "class": "logging.FileHandler",
            "formatter": "standard",
            "filename": str(BASE_DIR / "app.log"),
            "mode": "a",
            "encoding": "utf-8"
        },
    },
    "root": {
        "handlers": ["console", "file"],
        "level": "INFO",
    }
}