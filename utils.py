"""
Utility functions for NBA Points Prediction Model
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
import os

def setup_logging(log_file='nba_model.log'):
    """Setup logging configuration"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def ensure_dir(directory):
    """Ensure directory exists, create if not"""
    if not os.path.exists(directory):
        os.makedirs(directory)
        logging.info(f"Created directory: {directory}")

def calculate_rolling_stats(df, group_col, value_col, windows):
    """
    Calculate rolling statistics for specified windows
    
    Args:
        df: DataFrame with game data
        group_col: Column to group by (usually player_id)
        value_col: Column to calculate rolling stats on
        windows: List of window sizes (e.g., [5, 10, 15])
    
    Returns:
        DataFrame with rolling statistics added
    """
    df = df.sort_values([group_col, 'GAME_DATE'])
    
    result_df = df.copy()
    
    for window in windows:
        rolling = df.groupby(group_col)[value_col].rolling(window=window, min_periods=1).agg(['mean', 'std'])
        
        # Flatten MultiIndex columns
        rolling.columns = [f'{value_col}_rolling_{window}_mean', f'{value_col}_rolling_{window}_std']
        rolling = rolling.reset_index()
        
        # Merge back to result_df
        result_df = result_df.merge(
            rolling[['level_1', f'{value_col}_rolling_{window}_mean', f'{value_col}_rolling_{window}_std']],
            left_index=True, right_on='level_1',
            how='left'
        )
        result_df = result_df.drop('level_1', axis=1)
    
    return result_df

def calculate_usage_rate(df):
    """
    Calculate player usage rate
    Usage Rate = (FGA + 0.44 * FTA + TOV) * (Team MIN / 5) / (MIN * Team FGA + 0.44 * Team FTA + Team TOV)
    """
    # Approximate usage rate without team context
    df['USAGE_RATE'] = (df['FGA'] + 0.44 * df['FTA'] + df['TOV']) / (df['MIN'] + 1)
    return df

def calculate_true_shooting(df):
    """
    Calculate True Shooting Percentage
    TS% = PTS / (2 * (FGA + 0.44 * FTA))
    """
    df['TS_PCT'] = df['PTS'] / (2 * (df['FGA'] + 0.44 * df['FTA']) + 0.001)
    return df

def calculate_player_efficiency(df):
    """
    Calculate simplified Player Efficiency Rating
    PER approximation: (PTS + REB + AST + STL + BLK - TOV - FGA - 0.44 * FTA) / MIN
    """
    df['PER_approx'] = (
        df['PTS'] + df['REB'] + df['AST'] + df['STL'] + df['BLK'] - 
        df['TOV'] - df['FGA'] - 0.44 * df['FTA']
    ) / (df['MIN'] + 1)
    return df

def calculate_rest_days(df):
    """
    Calculate days of rest between games
    """
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    df = df.sort_values(['PLAYER_ID', 'GAME_DATE'])
    df['DAYS_REST'] = df.groupby('PLAYER_ID')['GAME_DATE'].diff().dt.days
    df['DAYS_REST'] = df['DAYS_REST'].fillna(0)
    df['IS_BACK_TO_BACK'] = (df['DAYS_REST'] == 1).astype(int)
    
    return df

def save_predictions(predictions_df, filename=None):
    """
    Save predictions to file
    """
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{PREDICTIONS_DIR}/predictions_{timestamp}.csv"
    
    ensure_dir(os.path.dirname(filename))
    predictions_df.to_csv(filename, index=False)
    logging.info(f"Predictions saved to {filename}")
    
def load_data(file_path):
    """Load data from file"""
    if file_path.endswith('.csv'):
        return pd.read_csv(file_path)
    elif file_path.endswith('.parquet'):
        return pd.read_parquet(file_path)
    else:
        raise ValueError(f"Unsupported file format: {file_path}")

def save_data(df, file_path):
    """Save data to file"""
    ensure_dir(os.path.dirname(file_path))
    
    if file_path.endswith('.csv'):
        df.to_csv(file_path, index=False)
    elif file_path.endswith('.parquet'):
        df.to_parquet(file_path, index=False)
    else:
        raise ValueError(f"Unsupported file format: {file_path}")
    
    logging.info(f"Data saved to {file_path}")

