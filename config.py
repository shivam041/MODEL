"""
Configuration parameters for NBA Points Prediction Model
"""

# Data collection settings
SEASONS_TO_COLLECT = 5
START_SEASON = "2019-20"  # Will collect data from this season onwards
CURRENT_SEASON = "2024-25"

# Rolling statistics windows
ROLLING_WINDOWS = [5, 10, 15, 20]

# Feature engineering thresholds
MIN_GAMES_PLAYED = 3  # Minimum games to include in analysis
MIN_MINUTES_PER_GAME = 10  # Minimum minutes to consider as significant playing time

# Model settings
N_TRIALS_OPTUNA = 100  # Number of optimization trials
CROSS_VALIDATION_FOLDS = 5
TEST_SEASON = "2023-24"  # Latest complete season for testing
VALIDATION = "2022-23"

# Prediction settings
CONFIDENCE_LEVEL = 0.95  # For prediction intervals
MIN_SAMPLES_LEAF = 5  # Minimum samples per leaf in tree-based models

# File paths
DATA_DIR = "data"
RAW_DATA_DIR = "data/raw"
PROCESSED_DATA_DIR = "data/processed"
MODELS_DIR = "models"
PREDICTIONS_DIR = "predictions"

# Important NBA stats categories to track
STAT_CATEGORIES = [
    'PTS', 'FGM', 'FGA', 'FG_PCT', 'FG3M', 'FG3A', 'FG3_PCT',
    'FTM', 'FTA', 'FT_PCT', 'REB', 'AST', 'STL', 'BLK', 'TOV',
    'MIN', 'PLUS_MINUS'
]

# Positions for defensive rating calculations
POSITIONS = ['PG', 'SG', 'SF', 'PF', 'C']

# Random seed for reproducibility
RANDOM_SEED = 42

# LSTM Embedding Model settings
LSTM_SEQUENCE_LENGTH = 10
LSTM_UNITS = 64
LSTM_EMBEDDING_DIM = 16  # Per head (attempts and efficiency)
LSTM_DROPOUT = 0.2
LSTM_BATCH_SIZE = 32
LSTM_EPOCHS = 100
LSTM_LEARNING_RATE = 0.001

