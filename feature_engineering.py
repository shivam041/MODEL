"""
Feature engineering module for NBA points prediction model
Creates advanced features from raw game data
"""

import pandas as pd
import numpy as np
import logging
from datetime import datetime

import config
from utils import calculate_rolling_stats, calculate_usage_rate, calculate_true_shooting
from utils import calculate_player_efficiency, calculate_rest_days, setup_logging

logger = setup_logging()

def create_rolling_features(df):
    """
    Create rolling statistics for key metrics
    """
    logger.info("Creating rolling features...")
    
    df = df.copy()
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    df = df.sort_values(['PLAYER_ID', 'GAME_DATE'])
    
    # Key metrics for rolling stats
    metrics = ['PTS', 'MIN', 'REB', 'AST', 'FG_PCT', 'FG3_PCT', 'FT_PCT', 'FGA', 'TOV']
    
    for metric in metrics:
        if metric in df.columns:
            for window in config.ROLLING_WINDOWS:
                # Calculate rolling mean (use shift(1) to prevent data leakage)
                # Only look at previous games, not current game
                df[f'{metric}_rolling_{window}'] = df.groupby('PLAYER_ID')[metric].transform(
                    lambda x: x.shift(1).rolling(window=window, min_periods=1).mean()
                )
                
                # Calculate rolling standard deviation
                df[f'{metric}_rolling_{window}_std'] = df.groupby('PLAYER_ID')[metric].transform(
                    lambda x: x.shift(1).rolling(window=window, min_periods=1).std().fillna(0)
                )
    
    return df
def add_star_absence_features(df):
    """
    Add indicators for star teammate absences and on/off rolling aggregates.
    Stars are defined as the top-3 players by total minutes in the season for each team.
    STAR*_OUT flags are based on whether that star logged minutes in the same GAME_ID.
    Rolling on/off aggregates (shifted) summarize player's past when stars were out.
    """
    if not {'TEAM_ID', 'PLAYER_ID', 'SEASON', 'GAME_ID', 'MIN'}.issubset(set(df.columns)):
        return df

    work = df.copy()
    # Identify top-3 minute leaders per team-season
    season_minutes = (
        work.groupby(['TEAM_ID', 'SEASON', 'PLAYER_ID'])['MIN']
        .sum()
        .reset_index()
    )
    leaders = (
        season_minutes.sort_values(['TEAM_ID', 'SEASON', 'MIN'], ascending=[True, True, False])
        .groupby(['TEAM_ID', 'SEASON'])
        .head(3)
    )

    # Map team-season -> list of top star ids (up to 3)
    leader_map = {}
    for r in leaders.itertuples(index=False):
        key = (getattr(r, 'TEAM_ID'), getattr(r, 'SEASON'))
        leader_map.setdefault(key, []).append(getattr(r, 'PLAYER_ID'))

    # Quick lookup for attendance tuples
    attendance = set(zip(work['GAME_ID'], work['TEAM_ID'], work['PLAYER_ID']))

    # Build flags
    star1_out = []
    star2_out = []
    star3_out = []

    for r in work.itertuples(index=False):
        team_id = getattr(r, 'TEAM_ID')
        season = getattr(r, 'SEASON')
        game_id = getattr(r, 'GAME_ID')
        player_id = getattr(r, 'PLAYER_ID')
        stars = leader_map.get((team_id, season), [])
        # Ensure we don't treat the player as their own star teammate
        stars = [s for s in stars if s != player_id]
        s1 = stars[0] if len(stars) > 0 else None
        s2 = stars[1] if len(stars) > 1 else None
        s3 = stars[2] if len(stars) > 2 else None

        def is_out(sid):
            if sid is None:
                return 0
            return 0 if (game_id, team_id, sid) in attendance else 1

        star1_out.append(is_out(s1))
        star2_out.append(is_out(s2))
        star3_out.append(is_out(s3))

    work['STAR1_OUT'] = star1_out
    work['STAR2_OUT'] = star2_out
    work['STAR3_OUT'] = star3_out
    work['STAR_ANY_OUT'] = work[['STAR1_OUT', 'STAR2_OUT', 'STAR3_OUT']].max(axis=1)

    # Rolling aggregates of player's own stats in games where stars were out (shifted)
    work = work.sort_values(['PLAYER_ID', 'GAME_DATE'])

    # Mask previous games with star out
    star_out_shifted = work.groupby('PLAYER_ID')['STAR_ANY_OUT'].shift(1).fillna(0)
    pts_shift = work.groupby('PLAYER_ID')['PTS'].shift(1)
    fga_shift = work.groupby('PLAYER_ID')['FGA'].shift(1)

    # Create conditional rolling means with window 10 as a starting point
    # We approximate by zeroing non-matching rows before rolling then divide by count
    window = 10
    pts_where_out = (pts_shift * (star_out_shifted > 0).astype(int))
    fga_where_out = (fga_shift * (star_out_shifted > 0).astype(int))

    work['ONOFF_PTS_MEAN_OUT_10'] = (
        work.groupby('PLAYER_ID')[pts_where_out]
        .apply(lambda s: s.rolling(window=window, min_periods=1).sum())
        .values /
        work.groupby('PLAYER_ID')[star_out_shifted]
        .apply(lambda s: s.rolling(window=window, min_periods=1).sum().replace(0, pd.NA))
        .values
    )
    work['ONOFF_PTS_MEAN_OUT_10'] = work['ONOFF_PTS_MEAN_OUT_10'].fillna(method='ffill').fillna(0)

    work['ONOFF_FGA_MEAN_OUT_10'] = (
        work.groupby('PLAYER_ID')[fga_where_out]
        .apply(lambda s: s.rolling(window=window, min_periods=1).sum())
        .values /
        work.groupby('PLAYER_ID')[star_out_shifted]
        .apply(lambda s: s.rolling(window=window, min_periods=1).sum().replace(0, pd.NA))
        .values
    )
    work['ONOFF_FGA_MEAN_OUT_10'] = work['ONOFF_FGA_MEAN_OUT_10'].fillna(method='ffill').fillna(0)

    # Per-star deltas: estimate player's per36 uplift when each star is out (rolling)
    for i, flag in enumerate(['STAR1_OUT', 'STAR2_OUT', 'STAR3_OUT'], start=1):
        if flag in work.columns:
            mask_shift = work.groupby('PLAYER_ID')[flag].shift(1).fillna(0)
            per36_shift = work.groupby('PLAYER_ID')['PTS_PER36'].shift(1)
            num = work.groupby('PLAYER_ID')[(per36_shift * (mask_shift > 0).astype(int))] \
                .apply(lambda s: s.rolling(window=10, min_periods=1).sum()).values
            den = work.groupby('PLAYER_ID')[mask_shift] \
                .apply(lambda s: s.rolling(window=10, min_periods=1).sum().replace(0, pd.NA)).values
            uplift = (num / den)
            work[f'ONOFF_DELTA_S{i}'] = uplift - work.groupby('PLAYER_ID')['PTS_PER36'].shift(1)
            work[f'ONOFF_DELTA_S{i}'] = work[f'ONOFF_DELTA_S{i}'].fillna(0)

    return work

def create_advanced_metrics(df):
    """
    Create advanced basketball metrics
    """
    logger.info("Creating advanced metrics...")
    
    df = df.copy()
    
    # Calculate usage rate
    df = calculate_usage_rate(df)
    
    # Calculate true shooting percentage
    df = calculate_true_shooting(df)
    
    # Calculate player efficiency
    df = calculate_player_efficiency(df)
    
    # Usage share: player's FGA divided by team's FGA (both lagged by 1 to avoid leakage)
    if 'TEAM_FGA' in df.columns:
        df['USAGE_SHARE'] = (df['FGA'].shift(1)) / (df['TEAM_FGA'].shift(1) + 0.001)
    
    # Points per minute (lagged to avoid leakage)
    df['PTS_PER_MIN'] = (df['PTS'].shift(1)) / (df['MIN'].shift(1) + 0.001)
    # Per-36 points (lagged)
    df['PTS_PER36'] = 36.0 * (df['PTS'].shift(1)) / (df['MIN'].shift(1) + 0.001)
    # Log1p points (lagged) as a stable alternative target feature
    df['LOG1P_PTS_LAG'] = np.log1p(df['PTS'].shift(1))
    
    # Field goal attempts per minute (lagged)
    df['FGA_PER_MIN'] = (df['FGA'].shift(1)) / (df['MIN'].shift(1) + 0.001)
    
    # Assist to turnover ratio (lagged)
    df['AST_TO_TOV'] = (df['AST'].shift(1)) / (df['TOV'].shift(1) + 0.001)
    
    # Double-double indicator
    df['DOUBLE_DOUBLE'] = (((df['PTS'].shift(1) >= 10) & (df['REB'].shift(1) >= 10)).astype(int) | \
                          ((df['PTS'].shift(1) >= 10) & (df['AST'].shift(1) >= 10)).astype(int))
    
    return df

def create_decomposed_attempts_efficiencies(df):
    """
    Adds lagged per-minute and per-36 rates and lagged single-game efficiencies for decomposition modeling.
    - FGA_PER_MIN_LAG, FG3A_PER_MIN_LAG, FTA_PER_MIN_LAG
    - FGA_PER36_LAG, FG3A_PER36_LAG, FTA_PER36_LAG
    - FG_PCT_LAG, FG3_PCT_LAG, FT_PCT_LAG (strictly prior game)
    - Rolling (5, 10, 20, 30) means/stds for all above (using shift(1) for ALL)
    """
    df = df.copy()
    # Lagged version: prior game only to prevent leakage
    df['FGA_PER_MIN_LAG'] = (df['FGA'].shift(1)) / (df['MIN'].shift(1) + 1e-6)
    df['FG3A_PER_MIN_LAG'] = (df['FG3A'].shift(1)) / (df['MIN'].shift(1) + 1e-6)
    df['FTA_PER_MIN_LAG'] = (df['FTA'].shift(1)) / (df['MIN'].shift(1) + 1e-6)

    df['FGA_PER36_LAG'] = 36.0 * (df['FGA'].shift(1)) / (df['MIN'].shift(1) + 1e-6)
    df['FG3A_PER36_LAG'] = 36.0 * (df['FG3A'].shift(1)) / (df['MIN'].shift(1) + 1e-6)
    df['FTA_PER36_LAG'] = 36.0 * (df['FTA'].shift(1)) / (df['MIN'].shift(1) + 1e-6)

    # Efficiencies (lagged)
    df['FG_PCT_LAG'] = df['FG_PCT'].shift(1)
    df['FG3_PCT_LAG'] = df['FG3_PCT'].shift(1)
    df['FT_PCT_LAG'] = df['FT_PCT'].shift(1)

    # NOTE: Rolling means/stds removed - replaced by LSTM embeddings
    # Rolling statistics are no longer generated for decomposed targets
    # Sequences will be created separately and embeddings extracted during training
    
    # Per-36 attempts (keep for reference, but no rolling stats)
    # These are kept for potential use in other features, but rolling stats removed

    return df

def create_sequence_data(df, sequence_length=None):
    """
    Create sequential input tensors for LSTM embeddings.
    
    For each player-game row, creates a sequence tensor of shape (T, F) where:
    - T = sequence_length (default 10 games)
    - F = 6 features: [FGA_PER_MIN, FG3A_PER_MIN, FTA_PER_MIN, FG_PCT, FG3_PCT, FT_PCT]
    
    Sequence for game G is: [Stats_{G-10}, Stats_{G-9}, ..., Stats_{G-1}] (all prior games)
    Players with <T games get zero-padded sequences at the beginning.
    
    Args:
        df: DataFrame with player game data, must have PLAYER_ID, GAME_DATE, and the 6 sequence features
        sequence_length: Length of sequence window (default from config.LSTM_SEQUENCE_LENGTH)
    
    Returns:
        DataFrame with added columns:
        - SEQUENCE: numpy array of shape (T, 6) for each row
        - SEQUENCE_MASK: binary mask (1 if real game, 0 if padded)
    """
    if sequence_length is None:
        sequence_length = config.LSTM_SEQUENCE_LENGTH
    
    logger.info(f"Creating sequence data with length={sequence_length}...")
    
    work = df.copy()
    
    # Ensure required columns exist
    required_cols = ['PLAYER_ID', 'GAME_DATE', 'FGA_PER_MIN_LAG', 'FG3A_PER_MIN_LAG', 
                     'FTA_PER_MIN_LAG', 'FG_PCT_LAG', 'FG3_PCT_LAG', 'FT_PCT_LAG']
    missing = [c for c in required_cols if c not in work.columns]
    if missing:
        logger.warning(f"Missing required columns for sequences: {missing}. Creating placeholder sequences.")
        work['SEQUENCE'] = [np.zeros((sequence_length, 6))] * len(work)
        work['SEQUENCE_MASK'] = [np.zeros(sequence_length, dtype=int)] * len(work)
        return work
    
    # Sort by player and date
    work['GAME_DATE'] = pd.to_datetime(work['GAME_DATE'])
    work = work.sort_values(['PLAYER_ID', 'GAME_DATE']).reset_index(drop=True)
    
    # Sequence features (in order)
    seq_features = ['FGA_PER_MIN_LAG', 'FG3A_PER_MIN_LAG', 'FTA_PER_MIN_LAG',
                    'FG_PCT_LAG', 'FG3_PCT_LAG', 'FT_PCT_LAG']
    
    # Create sequences in sorted order, then map back
    work['_original_idx'] = range(len(work))
    work_sorted = work.sort_values(['PLAYER_ID', 'GAME_DATE']).reset_index(drop=True)
    
    sequences = []
    masks = []
    
    # Group by player to create sequences
    for player_id, player_group in work_sorted.groupby('PLAYER_ID'):
        player_group = player_group.sort_values('GAME_DATE').reset_index(drop=True)
        n_games = len(player_group)
        
        # For each game, extract the sequence of prior games
        for idx in range(n_games):
            # Get last T games before current game (shift ensures we don't use current game)
            # We want games at indices [idx-T, idx-T+1, ..., idx-1] (all before idx)
            start_idx = max(0, idx - sequence_length)
            end_idx = idx  # Current game is excluded
            
            # Extract sequence values
            seq_values = []
            mask_values = []
            
            # If we don't have enough prior games, pad with zeros
            num_prior = end_idx - start_idx
            if num_prior < sequence_length:
                # Prepend zeros for padding
                num_pad = sequence_length - num_prior
                for _ in range(num_pad):
                    seq_values.append([0.0] * 6)
                    mask_values.append(0)
            
            # Add actual game data (from oldest to newest)
            # For game at index i, we want the actual stats from that game
            # Since FGA_PER_MIN_LAG is already lagged, we need to compute actual rates from raw stats
            for i in range(start_idx, end_idx):
                row = player_group.iloc[i]
                # Compute actual per-minute rates and percentages from this game
                min_val = row.get('MIN', 0.0)
                if min_val > 0:
                    fga_pm = row.get('FGA', 0.0) / min_val
                    fg3a_pm = row.get('FG3A', 0.0) / min_val
                    fta_pm = row.get('FTA', 0.0) / min_val
                else:
                    fga_pm = fg3a_pm = fta_pm = 0.0
                
                seq_row = [
                    fga_pm,
                    fg3a_pm,
                    fta_pm,
                    row.get('FG_PCT', 0.0),
                    row.get('FG3_PCT', 0.0),
                    row.get('FT_PCT', 0.0)
                ]
                seq_values.append(seq_row)
                mask_values.append(1)
            
            # Convert to numpy array - ensure shape is (sequence_length, 6)
            seq_array = np.array(seq_values, dtype=np.float32)
            mask_array = np.array(mask_values, dtype=np.int32)
            
            # Ensure correct shape
            if seq_array.shape != (sequence_length, 6):
                logger.warning(f"Sequence shape mismatch: {seq_array.shape}, expected ({sequence_length}, 6)")
                # Pad or truncate if needed
                if seq_array.shape[0] < sequence_length:
                    pad_len = sequence_length - seq_array.shape[0]
                    seq_array = np.pad(seq_array, ((pad_len, 0), (0, 0)), mode='constant', constant_values=0)
                    mask_array = np.pad(mask_array, (pad_len, 0), mode='constant', constant_values=0)
                elif seq_array.shape[0] > sequence_length:
                    seq_array = seq_array[-sequence_length:]
                    mask_array = mask_array[-sequence_length:]
            
            # Replace NaN/Inf with 0 and clip extreme values
            seq_array = np.nan_to_num(seq_array, nan=0.0, posinf=0.0, neginf=0.0)
            # Clip percentages to [0, 1] and attempts to reasonable range
            seq_array[:, :3] = np.clip(seq_array[:, :3], 0.0, 5.0)  # Attempts per minute (max 5 seems reasonable)
            seq_array[:, 3:] = np.clip(seq_array[:, 3:], 0.0, 1.0)   # Percentages
            
            sequences.append(seq_array)
            masks.append(mask_array)
    
    # Assign sequences to sorted DataFrame
    work_sorted['SEQUENCE'] = sequences
    work_sorted['SEQUENCE_MASK'] = masks
    
    # Restore original order
    work_sorted = work_sorted.sort_values('_original_idx').reset_index(drop=True)
    work_sorted.drop(columns=['_original_idx'], inplace=True)
    
    logger.info(f"Created sequences: shape={sequences[0].shape if sequences else 'N/A'}, "
                f"total sequences={len(sequences)}")
    
    return work_sorted

def extract_lstm_embeddings(df, lstm_model):
    """
    Extract LSTM embeddings from sequences and add as features to DataFrame.
    
    Args:
        df: DataFrame with SEQUENCE column containing numpy arrays
        lstm_model: Trained LSTMEmbeddingModel instance
    
    Returns:
        DataFrame with added columns:
        - LSTM_ATTEMPTS_EMB_{i} for i in range(16)
        - LSTM_EFFICIENCY_EMB_{i} for i in range(16)
    """
    logger.info("Extracting LSTM embeddings...")
    
    if 'SEQUENCE' not in df.columns:
        logger.warning("No SEQUENCE column found. Creating placeholder embeddings.")
        for i in range(16):
            df[f'LSTM_ATTEMPTS_EMB_{i}'] = 0.0
            df[f'LSTM_EFFICIENCY_EMB_{i}'] = 0.0
        return df
    
    # Convert sequences to numpy array - stack into 3D array (N, T, F)
    seq_list = []
    sequence_length = config.LSTM_SEQUENCE_LENGTH
    
    for i, seq in enumerate(df['SEQUENCE'].values):
        if isinstance(seq, np.ndarray):
            if seq.shape == (sequence_length, 6):
                seq_list.append(seq.astype(np.float32))
            else:
                logger.warning(f"Sequence {i} has wrong shape: {seq.shape}, expected ({sequence_length}, 6). Creating zero sequence.")
                seq_list.append(np.zeros((sequence_length, 6), dtype=np.float32))
        elif isinstance(seq, str):
            # Try to deserialize string representation of array
            try:
                # Try eval as a fallback (if it's a string representation)
                import ast
                seq_eval = ast.literal_eval(seq)
                seq_array = np.array(seq_eval, dtype=np.float32)
                if seq_array.shape == (sequence_length, 6):
                    seq_list.append(seq_array)
                else:
                    logger.warning(f"Deserialized sequence {i} has wrong shape: {seq_array.shape}. Creating zero sequence.")
                    seq_list.append(np.zeros((sequence_length, 6), dtype=np.float32))
            except:
                # If deserialization fails, create zero sequence
                if i < 10:  # Only log first few to avoid spam
                    logger.warning(f"Sequence {i} is string and cannot be deserialized. Creating zero sequence.")
                seq_list.append(np.zeros((sequence_length, 6), dtype=np.float32))
        else:
            # Handle case where sequence might be corrupted/other type
            if i < 10:  # Only log first few to avoid spam
                logger.warning(f"Sequence {i} invalid type: {type(seq)}, creating zero sequence")
            seq_list.append(np.zeros((sequence_length, 6), dtype=np.float32))
    
    # Stack into 3D array: (N, sequence_length, 6)
    if len(seq_list) == 0:
        logger.error("No valid sequences found. Creating zero embeddings.")
        sequences = np.zeros((len(df), sequence_length, 6), dtype=np.float32)
    else:
        sequences = np.stack(seq_list, axis=0).astype(np.float32)
    
    # Verify shape
    expected_shape = (len(df), sequence_length, 6)
    if sequences.shape != expected_shape:
        raise ValueError(f"Invalid sequences shape: {sequences.shape}, expected {expected_shape}")
    
    # Check for NaN/Inf
    if np.any(np.isnan(sequences)) or np.any(np.isinf(sequences)):
        logger.warning("Found NaN/Inf in sequences. Replacing with 0.")
        sequences = np.nan_to_num(sequences, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Extract embeddings
    embeddings = lstm_model.extract_embeddings(sequences)
    
    # Add embedding columns to DataFrame
    attempts_emb = embeddings['attempts_emb']  # Shape: (N, 16)
    efficiency_emb = embeddings['efficiency_emb']  # Shape: (N, 16)
    
    for i in range(16):
        df[f'LSTM_ATTEMPTS_EMB_{i}'] = attempts_emb[:, i]
        df[f'LSTM_EFFICIENCY_EMB_{i}'] = efficiency_emb[:, i]
    
    logger.info(f"Extracted embeddings: {len(df)} rows, 32 embedding features added")
    
    return df

def season_normalize(df):
    """Z-normalize select features by season to stabilize distributions."""
    if 'SEASON' not in df.columns:
        return df
    df = df.copy()
    to_norm = []
    # Existing
    for col in ['PTS_PER_MIN', 'PTS_PER36', 'USAGE_RATE', 'TS_PCT', 'PER_approx']:
        if col in df.columns:
            to_norm.append(col)
    # New decomposed attempts/efficiencies (if present)
    for col in ["FGA_PER_MIN_LAG", "FG3A_PER_MIN_LAG", "FTA_PER_MIN_LAG",
                "FG_PCT_LAG", "FG3_PCT_LAG", "FT_PCT_LAG",
                "FGA_PER36_LAG", "FG3A_PER36_LAG", "FTA_PER36_LAG"]:
        if col in df.columns:
            to_norm.append(col)
    for col in to_norm:
        mean = df.groupby('SEASON')[col].transform('mean')
        std = df.groupby('SEASON')[col].transform('std').replace(0, np.nan)
        df[f'{col}_ZN'] = (df[col] - mean) / (std + 1e-6)
    return df

def create_context_features(df):
    """
    Create game context features (home/away, rest, etc.)
    """
    logger.info("Creating context features...")
    
    df = df.copy()
    
    # Calculate rest days
    df = calculate_rest_days(df)
    
    # Home/away indicator (based on MATCHUP column if available)
    if 'MATCHUP' in df.columns:
        df['IS_HOME'] = df['MATCHUP'].str.contains('vs').astype(int)
    else:
        df['IS_HOME'] = 0  # Default if not available
    
    # Extract opponent team
    if 'MATCHUP' in df.columns:
        df['OPPONENT'] = df['MATCHUP'].str.replace('vs. ', '').str.replace('@ ', '')
    
    return df

def calculate_opponent_defensive_features(df):
    """
    Calculate opponent defensive ratings and add to player data
    This is a simplified version - in production, you'd need more detailed opponent stats
    """
    logger.info("Calculating opponent defensive features...")
    
    df = df.copy()
    
    # Existing opponent aggregates
    if 'OPPONENT' in df.columns and 'GAME_DATE' in df.columns:
        # Opponent allowed metrics per date (use prior-only via shift when rolling)
        opponent_stats = df.groupby(['OPPONENT', 'GAME_DATE']).agg({
            'PTS': 'mean',
            'FGA': 'mean',
            'FG3A': 'mean',
            'FTA': 'mean'
        }).reset_index()
        opponent_stats.columns = ['OPPONENT', 'GAME_DATE', 'OPP_PTS_ALLOWED', 
                                  'OPP_FGA_ALLOWED', 'OPP_3PA_ALLOWED', 'OPP_FTA_ALLOWED']
        df = df.merge(opponent_stats, on=['OPPONENT', 'GAME_DATE'], how='left')
        df = df.sort_values(['OPPONENT', 'GAME_DATE'])
        # Strictly lagged rolling mean (no leakage)
        df['OPP_DRTG_10G'] = df.groupby('OPPONENT')['OPP_PTS_ALLOWED'].transform(
            lambda x: x.shift(1).rolling(window=10, min_periods=1).mean()
        )

    # Team/opponent pace and DRtg approximations per game with strict lag
    if {'GAME_ID','TEAM_ID','FGA','FTA','TOV','PTS','GAME_DATE'}.issubset(df.columns):
        team_game = df.groupby(['GAME_ID','TEAM_ID','GAME_DATE']).agg({
            'FGA':'sum','FTA':'sum','TOV':'sum','PTS':'sum'
        }).reset_index()
        team_game['TEAM_POSSESS'] = team_game['FGA'] + 0.44*team_game['FTA'] + team_game['TOV']
        # Determine opponent team per game
        opp_map = {}
        for gid, ggrp in team_game.groupby('GAME_ID'):
            teams_in_game = ggrp['TEAM_ID'].tolist()
            if len(teams_in_game) == 2:
                t1, t2 = teams_in_game
                opp_map[(gid,t1)] = t2
                opp_map[(gid,t2)] = t1
        team_game['OPP_TEAM_ID'] = team_game.apply(lambda r: opp_map.get((r['GAME_ID'], r['TEAM_ID'])), axis=1)
        # Merge opponent points/possessions
        opp_cols = team_game[['GAME_ID','TEAM_ID','PTS','TEAM_POSSESS']].copy()
        opp_cols.columns = ['GAME_ID','OPP_TEAM_ID','OPP_PTS_GAME','OPP_POSSESS_GAME']
        team_game = team_game.merge(opp_cols, on=['GAME_ID','OPP_TEAM_ID'], how='left')
        # DRtg per 100 possessions for the team that game
        team_game['TEAM_DRTG_GAME'] = 100.0 * (team_game['OPP_PTS_GAME'] / (team_game['TEAM_POSSESS'] + 1e-6))
        # Rolling (5/10) by TEAM_ID (strict lag)
        team_game = team_game.sort_values(['TEAM_ID','GAME_DATE'])
        for w in [5,10]:
            team_game[f'TEAM_PACE_roll_{w}'] = team_game.groupby('TEAM_ID')['TEAM_POSSESS'].transform(lambda x: x.shift(1).rolling(window=w, min_periods=1).mean())
            team_game[f'TEAM_DRTG_roll_{w}'] = team_game.groupby('TEAM_ID')['TEAM_DRTG_GAME'].transform(lambda x: x.shift(1).rolling(window=w, min_periods=1).mean())
        # Opponent rolling pace via opponent team id
        opp_roll = team_game[['TEAM_ID','GAME_ID','OPP_TEAM_ID','GAME_DATE']].copy()
        for w in [5,10]:
            opp_vals = team_game[['TEAM_ID','GAME_ID','GAME_DATE',f'TEAM_PACE_roll_{w}']].copy()
            opp_vals.columns = ['OPP_TEAM_ID','GAME_ID','GAME_DATE',f'OPP_PACE_roll_{w}']
            opp_roll = opp_roll.merge(opp_vals, on=['OPP_TEAM_ID','GAME_ID','GAME_DATE'], how='left')
        # Map back to player rows by GAME_ID+TEAM_ID
        keep_cols = ['GAME_ID','TEAM_ID'] + [c for c in team_game.columns if c.startswith('TEAM_PACE_roll_') or c.startswith('TEAM_DRTG_roll_')]
        feat_map = team_game[keep_cols].drop_duplicates()
        df = df.merge(feat_map, on=['GAME_ID','TEAM_ID'], how='left')
        opp_keep = ['TEAM_ID','GAME_ID'] + [c for c in opp_roll.columns if c.startswith('OPP_PACE_roll_')]
        opp_feats = opp_roll[opp_keep].drop_duplicates()
        df = df.merge(opp_feats, on=['TEAM_ID','GAME_ID'], how='left')
    
    return df

def create_season_progress_features(df):
    """
    Create features related to season progress
    """
    logger.info("Creating season progress features...")
    
    df = df.copy()
    
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    
    # Game number in season for each player
    df = df.sort_values(['PLAYER_ID', 'SEASON', 'GAME_DATE'])
    df['GAME_NUM_IN_SEASON'] = df.groupby(['PLAYER_ID', 'SEASON']).cumcount() + 1
    
    # Month of game
    df['MONTH'] = df['GAME_DATE'].dt.month
    
    # Day of week
    df['DAY_OF_WEEK'] = df['GAME_DATE'].dt.dayofweek
    
    # Days since start of season (approximate)
    df['DAYS_SINCE_SEASON_START'] = df.groupby('SEASON')['GAME_DATE'].transform(
        lambda x: (x - x.min()).dt.days
    )
    
    # Approximate if game is after All-Star break (February 15)
    df['POST_ALLSTAR'] = (df['MONTH'] > 2).astype(int)
    
    return df

def create_interaction_features(df):
    """
    Create interaction features between variables
    """
    logger.info("Creating interaction features...")
    
    df = df.copy()
    
    # Rest * Minutes interaction (more rest typically means fresher legs)
    if 'MIN' in df.columns:
        df['REST_MULTIPLIED_MIN'] = df['DAYS_REST'] * df['MIN']
    
    # Usage * Minutes (high usage, high minutes = more scoring opportunity)
    if 'USAGE_RATE' in df.columns and 'MIN' in df.columns:
        df['USAGE_MIN_INTERACTION'] = df['USAGE_RATE'] * df['MIN']
    
    # Home advantage * recent form
    home_col = 'IS_HOME' if 'IS_HOME' in df.columns else None
    pts_col = 'PTS_rolling_5' if 'PTS_rolling_5' in df.columns else None
    
    if home_col and pts_col:
        df['HOME_FORM_INTERACTION'] = df[home_col] * df[pts_col]
    
    return df

def add_role_and_pos(df):
    """Add ROLE_TIER (STAR/ROLE/BENCH) and coarse POS (G/W/F/C/UNK)."""
    work = df.copy()
    # ROLE_TIER by season using average PTS per player
    try:
        if {'PLAYER_NAME','SEASON','PTS'}.issubset(work.columns):
            grp = work.groupby(['SEASON','PLAYER_NAME'])['PTS'].mean().reset_index(name='AVG_PTS_SEASON')
            work = work.merge(grp, on=['SEASON','PLAYER_NAME'], how='left')
            def _role_from_avg(v, season_vals):
                # thresholds at 80th and 40th percentiles per season
                p80 = np.nanpercentile(season_vals, 80)
                p40 = np.nanpercentile(season_vals, 40)
                if v >= p80:
                    return 'STAR'
                if v >= p40:
                    return 'ROLE'
                return 'BENCH'
            # compute per-season percentiles and map
            season_to_vals = {s: grp[grp['SEASON']==s]['AVG_PTS_SEASON'].values for s in grp['SEASON'].unique()}
            role_list = []
            for r in work.itertuples(index=False):
                s = getattr(r, 'SEASON', None)
                v = getattr(r, 'AVG_PTS_SEASON', np.nan)
                vals = season_to_vals.get(s, np.array([v]))
                role_list.append(_role_from_avg(v, vals))
            work['ROLE_TIER'] = role_list
    except Exception:
        work['ROLE_TIER'] = 'ROLE'
    # POS from existing POSITION if present; map to coarse buckets
    try:
        if 'POSITION' in work.columns:
            raw = work['POSITION'].fillna('UNK').astype(str).str.upper()
        else:
            raw = pd.Series(['UNK']*len(work))
        def _coarse(x):
            x = (x or 'UNK').upper()
            if any(k in x for k in ['PG','SG','G']):
                return 'G'
            if any(k in x for k in ['SF','W']):
                return 'W'
            if any(k in x for k in ['PF']):
                return 'F'
            if 'C' in x:
                return 'C'
            return 'UNK'
        work['POS'] = raw.map(_coarse)
    except Exception:
        work['POS'] = 'UNK'
    return work

def add_minutes_realism_features(df):
    """
    Adds FOUL_RATE, MIN_VAR_10, COACH_STABILITY, BLOWOUT_RISK columns.
    - FOUL_RATE: PF/MIN, lagged by 1 game
    - MIN_VAR_10: Std dev of MIN over last 10 (shifted)
    - COACH_STABILITY: Team rolling MIN std over 10 (shifted)
    - BLOWOUT_RISK: abs(rolling TEAM_PTS_10 - rolling OPP_PTS_10)
    """
    work = df.copy()
    # FOUL_RATE lagged
    if 'PF' in work.columns and 'MIN' in work.columns:
        work['FOUL_RATE'] = work.groupby('PLAYER_ID').apply(lambda x: (x['PF'].shift(1) / (x['MIN'].shift(1) + 1e-6))).reset_index(level=0, drop=True)
    # MIN_VAR_10 (often MIN_rolling_10_std is present, but ensure named for clarity)
    if 'MIN' in work.columns:
        work['MIN_VAR_10'] = work.groupby('PLAYER_ID')['MIN'].transform(lambda x: x.shift(1).rolling(10, min_periods=2).std())
    # COACH_STABILITY: rolling std of all player minutes per TEAM_ID/game/10g
    if {'TEAM_ID','GAME_DATE','MIN'}.issubset(work.columns):
        grouped = work.sort_values('GAME_DATE').groupby(['TEAM_ID','GAME_DATE'])['MIN'].mean().reset_index()
        grouped = grouped.sort_values(['TEAM_ID','GAME_DATE'])
        grouped['COACH_STABILITY'] = grouped.groupby('TEAM_ID')['MIN'].transform(lambda x: x.shift(1).rolling(10, min_periods=2).std())
        work = work.merge(grouped[['TEAM_ID','GAME_DATE','COACH_STABILITY']], on=['TEAM_ID','GAME_DATE'], how='left')
    # BLOWOUT_RISK: abs diff between rolling TEAM_PTS_10 and OPP_PTS_10 (group by TEAM)
    if {'TEAM_ID','GAME_DATE','PTS','OPPONENT'}.issubset(work.columns):
        # TEAM rolling 10-game mean points
        work['TEAM_PTS_rolling_10'] = work.groupby(['TEAM_ID'])['PTS'].transform(lambda x: x.shift(1).rolling(10, min_periods=2).mean())
        # OPP rolling same
        if 'OPPONENT' in work.columns and 'PTS' in work.columns:
            team_pts_opp = work.groupby(['OPPONENT','GAME_DATE'])['PTS'].mean().reset_index()
            team_pts_opp = team_pts_opp.rename(columns={'OPPONENT':'TEAM_ID','PTS':'OPP_PTS_rolling_10'})
            work = work.merge(team_pts_opp, on=['TEAM_ID','GAME_DATE'], how='left')
            work['BLOWOUT_RISK'] = (work['TEAM_PTS_rolling_10'] - work['OPP_PTS_rolling_10']).abs()
    return work

def add_positional_dvp(df):
    """Compute opponent Defense vs Position (DvP) with strict lag and differential vs league average per position."""
    work = df.copy()
    if not {'OPPONENT','GAME_DATE','PTS','POS'}.issubset(work.columns):
        work['DVP_ALLOWED_POS'] = np.nan
        work['DVP_DIFF_POS'] = np.nan
        return work
    work['GAME_DATE'] = pd.to_datetime(work['GAME_DATE'])
    work = work.sort_values(['OPPONENT','POS','GAME_DATE'])
    # Build per-opponent+pos rolling allowed points (strictly prior)
    opp_pos_daily = work.groupby(['OPPONENT','GAME_DATE','POS'])['PTS'].mean().reset_index(name='DVP_ALLOWED_POS_DAILY')
    opp_pos_daily = opp_pos_daily.sort_values(['OPPONENT','POS','GAME_DATE'])
    opp_pos_daily['DVP_ALLOWED_POS'] = opp_pos_daily.groupby(['OPPONENT','POS'])['DVP_ALLOWED_POS_DAILY'].transform(lambda x: x.shift(1).rolling(10, min_periods=1).mean())
    work = work.merge(opp_pos_daily[['OPPONENT','GAME_DATE','POS','DVP_ALLOWED_POS']], on=['OPPONENT','GAME_DATE','POS'], how='left')
    # League average by season+pos (stable baseline)
    if 'SEASON' in work.columns:
        league_pos = work.groupby(['SEASON','POS'])['PTS'].mean().reset_index(name='LEAGUE_POS_AVG')
        work = work.merge(league_pos, on=['SEASON','POS'], how='left')
        work['DVP_DIFF_POS'] = (work['DVP_ALLOWED_POS'] - work['LEAGUE_POS_AVG']) / (work['LEAGUE_POS_AVG'] + 1e-6)
        work.drop(columns=['LEAGUE_POS_AVG'], inplace=True)
    else:
        work['DVP_DIFF_POS'] = 0.0
    return work

def add_league_normalized_ratios(df):
    """Add league-normalized DRTG ratio and Pace ratio per season/date."""
    work = df.copy()
    # Require team-game derived features from calculate_opponent_defensive_features
    # TEAM_PACE_roll_*, TEAM_DRTG_roll_* exist; compute contemporaneous league means per date
    if 'GAME_DATE' not in work.columns:
        return work
    # Approximate single-day league pace via team-game possessions
    try:
        # Use TEAM_POSSESS proxy if present via merge; if not, fallback to rolling means
        # Compute per date league means of TEAM_PACE_roll_10 and TEAM_DRTG_roll_10
        for w in [10]:
            pace_col = f'TEAM_PACE_roll_{w}'
            drtg_col = f'TEAM_DRTG_roll_{w}'
            if pace_col in work.columns:
                league_pace = work.groupby('GAME_DATE')[pace_col].transform('mean')
                work['PACE_RATIO'] = work[pace_col] / (league_pace + 1e-6)
            if drtg_col in work.columns:
                league_drtg = work.groupby('GAME_DATE')[drtg_col].transform('mean')
                # DRTG ratio as League_Avg_ORtg / Opponent_DRTG approximation: invert to represent easier matchups > 1
                work['DRTG_RATIO'] = (league_drtg + 1e-6) / (work[drtg_col] + 1e-6)
    except Exception:
        pass
    return work

def add_adjusted_matchup_factor(df):
    """Create Adjusted Matchup Factor (AMF) = Pace_Ratio × DRTG_RATIO × (1 + DVP_DIFF_POS)."""
    work = df.copy()
    if 'PACE_RATIO' not in work.columns:
        work['PACE_RATIO'] = 1.0
    if 'DRTG_RATIO' not in work.columns:
        work['DRTG_RATIO'] = 1.0
    if 'DVP_DIFF_POS' not in work.columns:
        work['DVP_DIFF_POS'] = 0.0
    work['AMF'] = work['PACE_RATIO'] * work['DRTG_RATIO'] * (1.0 + work['DVP_DIFF_POS'])
    return work

def add_schedule_density(df):
    """Add schedule density and cumulative load features.
    - IS_2ND_OF_B2B: 1 if DAYS_REST == 0 and previous game was yesterday
    - IS_3RD_IN_4_NIGHTS: 1 if 3 games within last 4 days
    - IS_4TH_IN_5_NIGHTS: 1 if 4 games within last 5 days
    - CUMULATIVE_MIN_3G: sum of minutes over last 3 games (shifted)
    - SUSTAINED_HIGH_MIN: 1 if MIN_rolling_5 > 35
    - REST_DAYS_CATEGORICAL: {0,1,2,3+}
    """
    work = df.copy()
    if not {'PLAYER_ID','GAME_DATE','MIN','DAYS_REST'}.issubset(work.columns):
        # try to compute DAYS_REST if missing
        try:
            work['GAME_DATE'] = pd.to_datetime(work['GAME_DATE'])
            work = work.sort_values(['PLAYER_ID','GAME_DATE'])
            work['DAYS_REST'] = work.groupby('PLAYER_ID')['GAME_DATE'].diff().dt.days.fillna(0)
        except Exception:
            work['DAYS_REST'] = 0
    work['GAME_DATE'] = pd.to_datetime(work['GAME_DATE'])
    work = work.sort_values(['PLAYER_ID','GAME_DATE'])
    # Second of back-to-back: previous rest 0 days
    prev_rest = work.groupby('PLAYER_ID')['DAYS_REST'].shift(0)  # current row rest
    work['IS_2ND_OF_B2B'] = (prev_rest == 0).astype(int)
    # Windows for density counts
    def _games_in_window(series_dates, days):
        # count how many games within last 'days' (excluding current), using rolling count
        return series_dates.rolling(f'{days}D').count() - 1
    # compute per player rolling counts by time-based window
    grouped = work.groupby('PLAYER_ID', group_keys=False)
    count4 = grouped.apply(lambda g: _games_in_window(g.set_index('GAME_DATE').index.to_series(), 4)).reset_index(level=0, drop=True)
    count5 = grouped.apply(lambda g: _games_in_window(g.set_index('GAME_DATE').index.to_series(), 5)).reset_index(level=0, drop=True)
    work['IS_3RD_IN_4_NIGHTS'] = (count4 >= 2).astype(int)  # current is 3rd in 4 if prior 2 in window
    work['IS_4TH_IN_5_NIGHTS'] = (count5 >= 3).astype(int)  # prior 3 in window
    # Cumulative minutes last 3 games (shifted)
    work['CUMULATIVE_MIN_3G'] = work.groupby('PLAYER_ID')['MIN'].transform(lambda s: s.shift(1).rolling(3, min_periods=1).sum())
    # Sustained high minutes
    if 'MIN_rolling_5' in work.columns:
        work['SUSTAINED_HIGH_MIN'] = (work['MIN_rolling_5'] > 35).astype(int)
    else:
        work['SUSTAINED_HIGH_MIN'] = 0
    # Rest days categorical
    def _rest_bucket(x):
        if x <= 0:
            return 0
        if x == 1:
            return 1
        if x == 2:
            return 2
        return 3
    work['REST_DAYS_CAT'] = work['DAYS_REST'].apply(_rest_bucket)
    return work

def add_season_phase_flags(df):
    """Adds SEASON_PHASE_FIRST10 = 1 for first 10 player games in a season, else 0."""
    work = df.copy()
    if {'SEASON','PLAYER_ID','GAME_DATE'}.issubset(work.columns):
        work = work.sort_values(['PLAYER_ID','SEASON','GAME_DATE'])
        work['SEASON_PHASE_FIRST10'] = work.groupby(['PLAYER_ID','SEASON']).cumcount() < 10
        work['SEASON_PHASE_FIRST10'] = work['SEASON_PHASE_FIRST10'].astype(int)
    else:
        work['SEASON_PHASE_FIRST10'] = 0
    return work

def add_multi_season_baseline(df):
    """Leakage-safe baselines: expanding within-season mean (shifted) and previous seasons averages."""
    work = df.copy()
    if not {'PLAYER_ID','SEASON','GAME_DATE','PTS'}.issubset(work.columns):
        return work
    work['GAME_DATE'] = pd.to_datetime(work['GAME_DATE'])
    work = work.sort_values(['PLAYER_ID','SEASON','GAME_DATE'])
    # Expanding in-season average (prior games only)
    work['SEASON_EXP_AVG_PTS'] = work.groupby(['PLAYER_ID','SEASON'])['PTS'].transform(lambda s: s.shift(1).expanding(min_periods=1).mean())
    # Previous season averages per player (no current-season leakage)
    season_avg = work.groupby(['PLAYER_ID','SEASON'])['PTS'].mean().reset_index(name='SEASON_AVG_PTS')
    season_avg = season_avg.sort_values(['PLAYER_ID','SEASON'])
    season_avg['PREV_SEASON_AVG'] = season_avg.groupby('PLAYER_ID')['SEASON_AVG_PTS'].shift(1)
    season_avg['PREV2_SEASON_AVG'] = season_avg.groupby('PLAYER_ID')['SEASON_AVG_PTS'].shift(2)
    # Two-season baseline from prior seasons only
    season_avg['PTS_rolling_2_season'] = season_avg[['PREV_SEASON_AVG','PREV2_SEASON_AVG']].mean(axis=1)
    season_map = season_avg[['PLAYER_ID','SEASON','PTS_rolling_2_season','PREV_SEASON_AVG','PREV2_SEASON_AVG']]
    work = work.merge(season_map, on=['PLAYER_ID','SEASON'], how='left')
    work.rename(columns={'PREV_SEASON_AVG':'PTS_lag_1season','PREV2_SEASON_AVG':'PTS_lag_2season'}, inplace=True)
    return work

def add_trend_features(df):
    work = df.copy()
    if not {'PLAYER_ID', 'SEASON', 'PTS'}.issubset(work.columns):
        return work
    seas = work.groupby(['PLAYER_ID','SEASON'])['PTS'].mean().reset_index(name='CURR_SEASON_AVG')
    work = work.merge(seas, on=['PLAYER_ID','SEASON'], how='left')
    seas_sorted = seas.sort_values(['PLAYER_ID','SEASON'])
    prev_map = seas_sorted.groupby('PLAYER_ID')['CURR_SEASON_AVG'].apply(lambda s: s.shift(1)).reset_index()
    prev_map.rename(columns={'CURR_SEASON_AVG':'PREV_SEASON_AVG'}, inplace=True)
    work = work.merge(prev_map[['PLAYER_ID','PREV_SEASON_AVG']], on='PLAYER_ID', how='left')
    work['PTS_trend'] = (work['CURR_SEASON_AVG'] - work['PREV_SEASON_AVG']).fillna(0.0)
    work.drop(columns=['PREV_SEASON_AVG'], inplace=True)
    return work

def add_stability_index(df):
    work = df.copy()
    if not {'PLAYER_ID','GAME_DATE','PTS'}.issubset(work.columns):
        return work
    work = work.sort_values(['PLAYER_ID','GAME_DATE'])
    work['PTS_STABILITY_INDEX'] = work.groupby('PLAYER_ID')['PTS'].transform(lambda s: s.shift(1).rolling(10, min_periods=2).std()).fillna(5.0)
    return work

def add_eFG_pct(df):
    work = df.copy()
    if {'FGM','FG3M','FGA'}.issubset(work.columns):
        work['eFG_PCT'] = (work['FGM'] + 0.5*work['FG3M']) / (work['FGA'] + 1e-6)
        work['eFG_PCT_LAG'] = work.groupby('PLAYER_ID')['eFG_PCT'].shift(1)
        work['eFG_PCT_LAG_rolling_10'] = work.groupby('PLAYER_ID')['eFG_PCT_LAG'].transform(lambda s: s.rolling(10, min_periods=1).mean())
    else:
        work['eFG_PCT'] = 0.0
        work['eFG_PCT_LAG'] = 0.0
        work['eFG_PCT_LAG_rolling_10'] = 0.0
    return work

def engineer_features(raw_df):
    """
    Main feature engineering pipeline
    """
    logger.info("Starting feature engineering pipeline...")
    
    df = raw_df.copy()
    
    # Step 1: Create rolling features
    df = create_rolling_features(df)
    
    # DECOMPOSED ATTEMPTS+EFFICIENCIES
    df = create_decomposed_attempts_efficiencies(df)
    
    # Create sequences for LSTM embeddings (after lagged features are created)
    df = create_sequence_data(df)
    
    # Step 2: Create advanced metrics
    df = create_advanced_metrics(df)
    
    # Step 3: Create context features
    df = create_context_features(df)
    
    # Step 4: Calculate opponent defensive features
    df = calculate_opponent_defensive_features(df)
    
    # Phase 2 additions
    df = add_positional_dvp(df)
    df = add_league_normalized_ratios(df)
    df = add_adjusted_matchup_factor(df)
    
    # Step 5: Create season progress features
    df = create_season_progress_features(df)
    
    # Step 6: Add role and position features
    df = add_role_and_pos(df)

    # Step 6: Create interaction features
    df = create_interaction_features(df)

    # Step 6.5: Season normalization (operates on decomposed too)
    df = season_normalize(df)

    # Step 7: Star absence and on/off features
    df = add_star_absence_features(df)

    # Step 8: Add realism features
    df = add_minutes_realism_features(df)
    
    # Optional: winsorize points at p99 per season to reduce tail noise
    try:
        if 'SEASON' in df.columns and 'PTS' in df.columns:
            def _winsorize(group):
                cap = np.nanpercentile(group['PTS'], 99)
                group['PTS'] = np.minimum(group['PTS'], cap)
                return group
            df = df.groupby('SEASON', group_keys=False).apply(_winsorize)
    except Exception:
        pass

    logger.info(f"Feature engineering complete. Final shape: {df.shape}")
    logger.info(f"Columns: {df.columns.tolist()}")
    
    return df

def prepare_training_data(df, lstm_model=None):
    """
    Prepare data for model training by selecting features and handling missing values.
    
    Args:
        df: DataFrame with features
        lstm_model: Optional trained LSTMEmbeddingModel to extract embeddings
    """
    logger.info("Preparing training data...")
    
    # Exclude metadata and raw current-game box stats to prevent leakage
    exclude_cols = ['PLAYER_ID', 'PLAYER_NAME', 'GAME_DATE', 'MATCHUP', 'OPPONENT', 
                    'SEASON', 'MIN', 'Game_ID', 'SEASON_ID', 'Player_ID', 'WL', 'SEQUENCE', 'SEQUENCE_MASK']
    raw_box = {'FGM','FGA','FG_PCT','FG3M','FG3A','FG3_PCT','FTM','FTA','FT_PCT',
               'PTS','REB','AST','STL','BLK','TOV','PLUS_MINUS','eFG_PCT'}
    
    # Extract LSTM embeddings if model provided
    if lstm_model is not None:
        # Always recreate sequences to ensure they're valid numpy arrays
        # (CSV serialization corrupts them, so we need fresh sequences)
        logger.info("Recreating sequences for LSTM embedding extraction...")
        df = create_sequence_data(df)
        logger.info("Extracting LSTM embeddings...")
        df = extract_lstm_embeddings(df, lstm_model)
    
    # Whitelist tokens: only lagged/rolling/context features + LSTM embeddings
    whitelist_tokens = [
        '_LAG', '_rolling_', '_ROLL_', 'PACE_RATIO', 'DRTG_RATIO', 'AMF',
        'IS_HOME', 'DAYS_REST', 'REST_DAYS_CAT', 'IS_2ND_OF_B2B', 'IS_3RD_IN_4_NIGHTS', 'IS_4TH_IN_5_NIGHTS',
        'CUMULATIVE_MIN_3G', 'SUSTAINED_HIGH_MIN', 'ROLE_TIER', 'POS',
        'SEASON_PHASE_FIRST10', 'STAR', 'ONOFF', 'DVP_', 'TEAM_PACE_roll_', 'TEAM_DRTG_roll_', 'OPP_PACE_roll_',
        'LSTM_ATTEMPTS_EMB_', 'LSTM_EFFICIENCY_EMB_'  # LSTM embeddings
    ]
    
    # Candidate feature columns
    candidates = [c for c in df.columns if c not in exclude_cols and c != 'PTS']
    
    def _allowed(col: str) -> bool:
        if col in raw_box:
            return False
        # Exclude rolling features for decomposed targets (replaced by LSTM)
        excluded_patterns = [
            'FGA_PER_MIN_LAG_ROLL_MEAN_', 'FGA_PER_MIN_LAG_ROLL_STD_',
            'FG3A_PER_MIN_LAG_ROLL_MEAN_', 'FG3A_PER_MIN_LAG_ROLL_STD_',
            'FTA_PER_MIN_LAG_ROLL_MEAN_', 'FTA_PER_MIN_LAG_ROLL_STD_',
            'FG_PCT_LAG_ROLL_MEAN_', 'FG_PCT_LAG_ROLL_STD_',
            'FG3_PCT_LAG_ROLL_MEAN_', 'FG3_PCT_LAG_ROLL_STD_',
            'FT_PCT_LAG_ROLL_MEAN_', 'FT_PCT_LAG_ROLL_STD_'
        ]
        if any(pattern in col for pattern in excluded_patterns):
            return False
        for token in whitelist_tokens:
            if token in col:
                return True
        return False
    
    feature_cols = [c for c in candidates if _allowed(c)]
    
    # Keep only numeric
    df_types = df.dtypes
    feature_cols = [col for col in feature_cols if col in df_types and df_types[col] in ['int64', 'float64', 'int32', 'float32']]
    # Drop all-NaN
    feature_cols = [col for col in feature_cols if not df[col].isna().all()]
    
    # Fill missing
    df_processed = df.copy()
    if 'MIN' in df_processed.columns:
        df_processed = df_processed[df_processed['MIN'] >= 5].copy()
    for col in feature_cols:
        if df_processed[col].dtype in ['int64', 'float64']:
            df_processed[col] = df_processed[col].fillna(df_processed[col].median())
    
    logger.info(f"Selected {len(feature_cols)} numeric lagged/context features for modeling")
    
    return df_processed, feature_cols

def split_train_test(df, test_season, validation_season):
    """
    Split data into train, validation, and test sets by season
    """
    logger.info(f"Splitting data: Test={test_season}, Validation={validation_season}")
    
    train_df = df[~df['SEASON'].isin([test_season, validation_season])].copy()
    val_df = df[df['SEASON'] == validation_season].copy()
    test_df = df[df['SEASON'] == test_season].copy()
    
    logger.info(f"Train: {len(train_df)} samples")
    logger.info(f"Validation: {len(val_df)} samples")
    logger.info(f"Test: {len(test_df)} samples")
    
    return train_df, val_df, test_df

