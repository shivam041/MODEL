"""
Daily prediction pipeline for NBA games
"""

import pandas as pd
import numpy as np
import logging
from datetime import datetime

import config
from data_collection import fetch_current_day_games, get_all_players
from schedule import get_todays_games
from team_roster import get_rosters_for_games
from injuries import get_actives_and_outs
from calibration import apply_bias
from models import XGBModel
import joblib
from feature_engineering import engineer_features, prepare_training_data
from utils import setup_logging, ensure_dir, save_data
from nba_api.stats.endpoints import playergamelog
from nba_api.stats.static import players, teams
import time
import os
from typing import Optional, Dict, Set, Tuple
import json

logger = setup_logging()

# --- ADAPTIVE PRIORS BLENDING CONFIG ---
PRIORS_BLEND_K = 0.9     # Max weight on model when certain
PRIORS_BLEND_MIN = 0.4   # Min weight on model when uncertain (rest to prior)
PRIORS_UNCERT_CI_REF = 8.0  # Points of CI width for reference scaling
PRIORS_UNCERT_MIN_STD_REF = 4.0  # Minutes SD for reference scaling
PRIORS_ROLE_FACTOR = {  # Lower = weaker trust in model for that tier
    'STAR': 1.0,
    'ROLE': 0.8,
    'BENCH': 0.65
}

def get_player_to_team_mapping(df: pd.DataFrame) -> Dict[str, str]:
    """
    Create player name -> team abbreviation mapping from historical data
    Uses most recent team for each player
    """
    if 'PLAYER_NAME' not in df.columns:
        return {}
    
    # Try different possible column names
    team_col = None
    for col in ['TEAM_ABBREVIATION', 'TEAM_ID', 'MATCHUP']:
        if col in df.columns:
            team_col = col
            break
    
    if team_col == 'MATCHUP':
        # Extract team from MATCHUP column (format: "vs. TEAM" or "@ TEAM")
        try:
            df_copy = df.copy()
            df_copy['TEAM_ABBREV'] = df_copy['MATCHUP'].str.extract(r'(?:vs\.|@)\s*([A-Z]{3})')
            if df_copy['TEAM_ABBREV'].notna().any():
                player_team = df_copy.groupby('PLAYER_NAME')['TEAM_ABBREV'].last().to_dict()
                return {k: v for k, v in player_team.items() if pd.notna(v)}
        except Exception as e:
            logger.debug(f"Could not extract team from MATCHUP: {e}")
    
    elif team_col and team_col in ['TEAM_ABBREVIATION', 'TEAM_ID']:
        try:
            if team_col == 'TEAM_ABBREVIATION':
                player_team = df.groupby('PLAYER_NAME')[team_col].last().to_dict()
                return {k: v for k, v in player_team.items() if pd.notna(v)}
            else:
                # Map TEAM_ID to abbreviation
                team_list = teams.get_teams()
                team_map = {t['id']: t['abbreviation'] for t in team_list}
                player_team = df.groupby('PLAYER_NAME')[team_col].last().map(team_map).to_dict()
                return {k: v for k, v in player_team.items() if pd.notna(v)}
        except Exception as e:
            logger.debug(f"Could not build team mapping from {team_col}: {e}")
    
    # If no team data found, return empty dict
    logger.debug("No team column found in dataframe for team mapping")
    return {}


def get_teammates_map(player_team_map: Dict[str, str]) -> Dict[str, Set[str]]:
    """
    Create a map of player -> set of teammates (by team)
    """
    team_players: Dict[str, Set[str]] = {}
    for player, team in player_team_map.items():
        if team not in team_players:
            team_players[team] = set()
        team_players[team].add(player)
    
    # Reverse: for each player, get their teammates
    player_teammates: Dict[str, Set[str]] = {}
    for player, team in player_team_map.items():
        teammates = team_players.get(team, set()) - {player}
        player_teammates[player] = teammates
    
    return player_teammates


def adjust_predictions_for_absences(
    results: pd.DataFrame,
    outs: Set[str],
    historical_df: pd.DataFrame,
    player_team_map: Dict[str, str]
) -> pd.DataFrame:
    """
    Adjust predictions when teammates are OUT using:
    1. Historical ONOFF features if available
    2. Usage-based multipliers as fallback
    
    Args:
        results: DataFrame with predictions (must have Player_Name, Predicted_Points, Calibrated_Predicted_Points)
        outs: Set of player names who are OUT today
        historical_df: Historical data with ONOFF features
        player_team_map: Dict mapping player name -> team abbreviation
    
    Returns:
        DataFrame with adjusted predictions in 'Predicted_Points' and 'Calibrated_Predicted_Points'
    """
    if len(outs) == 0:
        logger.info("No players OUT, skipping adjustment")
        return results.copy()
    
    logger.info(f"Adjusting predictions for {len(outs)} OUT players...")
    
    # Get teammate mappings
    player_teammates = get_teammates_map(player_team_map)
    
    # Create results copy for adjustments
    adjusted = results.copy()
    adjusted['Adjustment_Factor'] = 1.0
    adjusted['Adjusted_Reason'] = ''
    
    # Track adjustments for logging
    adjustments_made = 0
    
    for idx, row in adjusted.iterrows():
        player_name = row['Player_Name']
        
        # Find teammates who are OUT
        teammates = player_teammates.get(player_name, set())
        out_teammates = teammates & outs
        
        if not out_teammates:
            continue  # No teammates out, no adjustment needed
        
        adjustment_factor = 1.0
        reason_parts = []
        
        # Method 1: Use historical ONOFF features if available
        onoff_used = False
        if 'PLAYER_NAME' in historical_df.columns:
            player_history = historical_df[historical_df['PLAYER_NAME'] == player_name]
            
            if len(player_history) > 0:
                # Get average points when stars out vs overall
                if 'ONOFF_PTS_MEAN_OUT_10' in player_history.columns and 'PTS_rolling_10' in player_history.columns:
                    pts_when_out = player_history['ONOFF_PTS_MEAN_OUT_10'].iloc[-1] if not pd.isna(player_history['ONOFF_PTS_MEAN_OUT_10'].iloc[-1]) else None
                    pts_overall = player_history['PTS_rolling_10'].iloc[-1] if not pd.isna(player_history['PTS_rolling_10'].iloc[-1]) else None
                    
                    if pts_when_out is not None and pts_overall is not None and pts_overall > 0:
                        factor = pts_when_out / pts_overall
                        # Cap adjustment between 0.95x and 1.3x
                        factor = max(0.95, min(1.3, factor))
                        adjustment_factor = factor
                        reason_parts.append(f"ONOFF: {factor:.2f}x")
                        onoff_used = True
        
        # Method 2: Usage-based adjustment if ONOFF not available
        if not onoff_used:
            # Simple heuristic: boost by ~5-15% per star teammate out
            # Count how many "important" teammates are out (assume top usage players)
            num_stars_out = min(len(out_teammates), 3)  # Cap at 3
            boost = 1.0 + (num_stars_out * 0.08)  # 8% per star teammate
            boost = min(1.3, boost)  # Cap at 30% boost
            adjustment_factor = boost
            reason_parts.append(f"Usage: {boost:.2f}x ({num_stars_out} teammates out)")
        
        # Apply adjustment
        old_pred = row.get('Calibrated_Predicted_Points', row['Predicted_Points'])
        new_pred = old_pred * adjustment_factor
        
        adjusted.at[idx, 'Predicted_Points'] = row['Predicted_Points'] * adjustment_factor
        adjusted.at[idx, 'Calibrated_Predicted_Points'] = new_pred
        adjusted.at[idx, 'Adjustment_Factor'] = adjustment_factor
        adjusted.at[idx, 'Adjusted_Reason'] = ', '.join(reason_parts)
        
        adjustments_made += 1
        
        if adjustments_made <= 10:  # Log first 10 adjustments
            logger.debug(f"  {player_name}: {old_pred:.1f} -> {new_pred:.1f} ({adjustment_factor:.2f}x) - {', '.join(reason_parts)}")
    
    logger.info(f"Applied adjustments to {adjustments_made} players with teammates OUT")
    
    return adjusted


def get_today_games_fallback(date_str: Optional[str] = None):
    from schedule import get_games_for_date
    games = get_games_for_date(date_str)
    if games:
        formatted = []
        for g in games:
            formatted.append({
                'away': g.get('awayTeam') or g.get('awayTricode', ''),
                'home': g.get('homeTeam') or g.get('homeTricode', ''),
                'awayTri': g.get('awayTricode', ''),
                'homeTri': g.get('homeTricode', ''),
                'time': g.get('tipoffZ', '')
            })
        return formatted
    return []

def make_daily_predictions(model, feature_columns):
    """
    Generate predictions for today's games based on recent player performance
    """
    logger.info("Generating daily predictions...")
    date_override = os.environ.get('PREDICT_DATE')
    todays_games = get_today_games_fallback(date_override)
    logger.info(f"Today's NBA Games ({len(todays_games)}):")
    for i, game in enumerate(todays_games, 1):
        logger.info(f"  {i}. {game['away']} @ {game['home']} ({game['time']})")
    
    # Fetch roster mapping for today's teams to improve player->team assignment
    try:
        roster_map = get_rosters_for_games(todays_games)
    except Exception as e:
        logger.warning(f"Failed to build roster map: {e}")
        roster_map = {}
    
    # Load historical data for predictions
    processed_file = f"{config.PROCESSED_DATA_DIR}/engineered_features.csv"
    
    if os.path.exists(processed_file):
        logger.info("\nLoading historical data to generate predictions...")
        df = pd.read_csv(processed_file)
        
        # Get the most recent games for each player
        df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
        df = df.sort_values('GAME_DATE', ascending=False)
        
        # Get the most recent games across all players
        recent_df = df.head(3000).copy()
        
        logger.info(f"Using {len(recent_df)} most recent historical games")
        
        # Build player-to-team mapping before preparing features (some columns may be dropped)
        player_team_map = get_player_to_team_mapping(recent_df)
        logger.info(f"Mapped {len(player_team_map)} players to teams")
        
        # Load LSTM model if available
        lstm_model = None
        lstm_path = f"{config.MODELS_DIR}/lstm_embeddings.keras"
        if os.path.exists(lstm_path):
            try:
                from models import LSTMEmbeddingModel
                lstm_model = LSTMEmbeddingModel()
                lstm_model.load(lstm_path)
                logger.info("Loaded LSTM embedding model for feature extraction")
                # Ensure sequences are created
                if 'SEQUENCE' not in recent_df.columns:
                    from feature_engineering import create_sequence_data
                    recent_df = create_sequence_data(recent_df)
            except Exception as e:
                logger.warning(f"Failed to load LSTM model: {e}. Proceeding without LSTM embeddings.")
        
        # Prepare features (will extract LSTM embeddings if model available)
        recent_df, _ = prepare_training_data(recent_df, lstm_model=lstm_model)
        
        # Ensure we have the same features as the model was trained on
        missing_features = set(feature_columns) - set(recent_df.columns)
        for feat in missing_features:
            recent_df[feat] = 0
        
        # Select only features the model expects
        X = recent_df[feature_columns]

        # Try two-stage models if available: minutes and rate
        minutes_path = f"{config.MODELS_DIR}/minutes_model.joblib"
        rate_path = f"{config.MODELS_DIR}/rate_model.joblib"
        attempts_prefix = f"{config.MODELS_DIR}/attempts_model"
        eff_prefix = f"{config.MODELS_DIR}/eff_model"
        # Determine segment per row
        seg_role = recent_df.get('ROLE_TIER', pd.Series(['ROLE']*len(recent_df)))
        seg_pos = recent_df.get('POS', pd.Series(['UNK']*len(recent_df)))
        use_two_stage = os.path.exists(minutes_path) and os.path.exists(rate_path)
        use_decomposed = os.path.exists(minutes_path) and \
                         os.path.exists(f"{attempts_prefix}_FGA_PER_MIN_LAG.joblib") and \
                         os.path.exists(f"{attempts_prefix}_FG3A_PER_MIN_LAG.joblib") and \
                         os.path.exists(f"{attempts_prefix}_FTA_PER_MIN_LAG.joblib") and \
                         os.path.exists(f"{eff_prefix}_FG_PCT_LAG.joblib") and \
                         os.path.exists(f"{eff_prefix}_FG3_PCT_LAG.joblib") and \
                         os.path.exists(f"{eff_prefix}_FT_PCT_LAG.joblib")
        pred_min = None
        pred_rate = None
        composed_pts = None
        comp = {}
        if use_decomposed:
            try:
                logger.info("Making predictions using decomposed models (Minutes + Attempts + Efficiencies)...")
                # Minutes (try segment first)
                pred_min = np.zeros(len(X))
                # Cache loaded models by segment name to avoid repeated loads
                cache = {}
                def load_model(path):
                    if path not in cache:
                        cache[path] = joblib.load(path)
                    return cache[path]
                for i in range(len(X)):
                    r = str(seg_role.iloc[i]) if i < len(seg_role) else 'ROLE'
                    p = str(seg_pos.iloc[i]) if i < len(seg_pos) else 'UNK'
                    seg_min_path = f"{config.MODELS_DIR}/minutes_model_{r}_{p}.joblib"
                    if os.path.exists(seg_min_path):
                        pred_min[i] = np.clip(load_model(seg_min_path).predict(X.iloc[[i]])[0], 0, 42)
                    else:
                        pred_min[i] = np.clip(load_model(minutes_path).predict(X.iloc[[i]])[0], 0, 42)
                # Attempts per minute (segment-aware)
                fga_pm = np.zeros(len(X)); fg3a_pm = np.zeros(len(X)); fta_pm = np.zeros(len(X))
                for i in range(len(X)):
                    r = str(seg_role.iloc[i]); p = str(seg_pos.iloc[i])
                    pref = f"{attempts_prefix}_{r}_{p}"
                    has_seg = all(os.path.exists(f"{pref}_{t}.joblib") for t in ["FGA_PER_MIN_LAG","FG3A_PER_MIN_LAG","FTA_PER_MIN_LAG"])
                    if has_seg:
                        fga_pm[i] = load_model(f"{pref}_FGA_PER_MIN_LAG.joblib").predict(X.iloc[[i]])[0]
                        fg3a_pm[i] = load_model(f"{pref}_FG3A_PER_MIN_LAG.joblib").predict(X.iloc[[i]])[0]
                        fta_pm[i] = load_model(f"{pref}_FTA_PER_MIN_LAG.joblib").predict(X.iloc[[i]])[0]
                    else:
                        fga_pm[i] = load_model(f"{attempts_prefix}_FGA_PER_MIN_LAG.joblib").predict(X.iloc[[i]])[0]
                        fg3a_pm[i] = load_model(f"{attempts_prefix}_FG3A_PER_MIN_LAG.joblib").predict(X.iloc[[i]])[0]
                        fta_pm[i] = load_model(f"{attempts_prefix}_FTA_PER_MIN_LAG.joblib").predict(X.iloc[[i]])[0]
                # Efficiencies (segment-aware)
                fg_pct = np.zeros(len(X)); fg3_pct = np.zeros(len(X)); ft_pct = np.zeros(len(X))
                for i in range(len(X)):
                    r = str(seg_role.iloc[i]); p = str(seg_pos.iloc[i])
                    pref = f"{eff_prefix}_{r}_{p}"
                    has_seg = all(os.path.exists(f"{pref}_{t}.joblib") for t in ["FG_PCT_LAG","FG3_PCT_LAG","FT_PCT_LAG"])
                    if has_seg:
                        fg_pct[i] = load_model(f"{pref}_FG_PCT_LAG.joblib").predict(X.iloc[[i]])[0]
                        fg3_pct[i] = load_model(f"{pref}_FG3_PCT_LAG.joblib").predict(X.iloc[[i]])[0]
                        ft_pct[i] = load_model(f"{pref}_FT_PCT_LAG.joblib").predict(X.iloc[[i]])[0]
                    else:
                        fg_pct[i] = load_model(f"{eff_prefix}_FG_PCT_LAG.joblib").predict(X.iloc[[i]])[0]
                        fg3_pct[i] = load_model(f"{eff_prefix}_FG3_PCT_LAG.joblib").predict(X.iloc[[i]])[0]
                        ft_pct[i] = load_model(f"{eff_prefix}_FT_PCT_LAG.joblib").predict(X.iloc[[i]])[0]
                # Clamp efficiencies and compose
                fg_pct = np.clip(fg_pct, 0.0, 1.0)
                fg3_pct = np.clip(fg3_pct, 0.0, 1.0)
                ft_pct = np.clip(ft_pct, 0.0, 1.0)
                FGA = np.maximum(0.0, fga_pm) * pred_min
                FG3A = np.maximum(0.0, fg3a_pm) * pred_min
                FTA = np.maximum(0.0, fta_pm) * pred_min
                FGM = np.clip(FGA * fg_pct, 0.0, None)
                FG3M = np.clip(FG3A * fg3_pct, 0.0, None)
                FTM = np.clip(FTA * ft_pct, 0.0, None)
                composed_pts = 2.0 * np.maximum(FGM - FG3M, 0.0) + 3.0 * FG3M + 1.0 * FTM
                comp = {
                    'PRED_MIN': pred_min,
                    'PRED_FGA': FGA,
                    'PRED_FG3A': FG3A,
                    'PRED_FTA': FTA,
                    'PRED_FG_PCT': fg_pct,
                    'PRED_FG3_PCT': fg3_pct,
                    'PRED_FT_PCT': ft_pct,
                    'PRED_FGM': FGM,
                    'PRED_FG3M': FG3M,
                    'PRED_FTM': FTM,
                }
                predictions = composed_pts
            except Exception as e:
                logger.warning(f"Decomposed prediction failed, trying two-stage or XGBoost fallback: {e}")
                if use_two_stage:
                    try:
                        logger.info("Falling back to two-stage (Minutes + Rate)...")
                        min_model = joblib.load(minutes_path)
                        rate_model = joblib.load(rate_path)
                        pred_min = np.clip(min_model.predict(X), 0, 42)
                        pred_rate = np.clip(rate_model.predict(X), 0, 1.5)
                        predictions = pred_min * pred_rate
                    except Exception as e2:
                        logger.warning(f"Two-stage fallback failed: {e2}")
                        predictions = model.predict(X)
                else:
                    predictions = model.predict(X)
        elif use_two_stage:
            try:
                logger.info("Making predictions using two-stage models (Minutes + Rate)...")
                min_model = joblib.load(minutes_path)
                rate_model = joblib.load(rate_path)
                pred_min = np.clip(min_model.predict(X), 0, 42)  # minutes clamp
                pred_rate = np.clip(rate_model.predict(X), 0, 1.5)  # points per minute clamp
                predictions = pred_min * pred_rate
            except Exception as e:
                logger.warning(f"Two-stage prediction failed, falling back to XGBoost: {e}")
                predictions = model.predict(X)
        else:
            logger.info("Making predictions using trained XGBoost model...")
            predictions = model.predict(X)
        
        # Create results dataframe
        results = pd.DataFrame({
            'Player_Name': recent_df.get('PLAYER_NAME', 'Unknown'),
            'Opponent': recent_df.get('OPPONENT', 'Unknown'),
            'Game_Date': recent_df.get('GAME_DATE', 'Unknown'),
            'Predicted_Points': predictions,
            'Recent_Games': 5
        })
        # Attach components when available
        if pred_min is not None:
            results['PRED_MIN'] = pred_min
        if pred_rate is not None:
            results['PRED_PPM'] = pred_rate
        for k, v in comp.items():
            if k not in results.columns:
                results[k] = v
        
        # Filter by roster participation and OUTs
        actives, outs = get_actives_and_outs()
        allowed_names = set(roster_map.keys()) if isinstance(roster_map, dict) else set()
        if allowed_names:
            before = len(results)
            results = results[results['Player_Name'].isin(allowed_names)].copy()
            logger.info(f"Filtered to today's rosters: {before} -> {len(results)}")
        # Always exclude OUT players if known
        if len(outs) > 0:
            before = len(results)
            results = results[~results['Player_Name'].isin(outs)].copy()
            logger.info(f"Excluded known OUT players: {before} -> {len(results)}")
        
        # Remove players with very low recent minutes to avoid rotation noise
        # If rolling minutes std/mean exist, use them; otherwise approximate from history
        min_cut = getattr(config, 'MIN_MINUTES_PER_GAME', 12)
        if 'MIN_rolling_10' in recent_df.columns and 'PLAYER_NAME' in recent_df.columns:
            # Merge MIN_rolling_10 by player name to align with filtered results
            min_df = recent_df[['PLAYER_NAME', 'MIN_rolling_10']].drop_duplicates(subset='PLAYER_NAME', keep='first')
            results = results.merge(min_df, left_on='Player_Name', right_on='PLAYER_NAME', how='left')
            results['RECENT_MIN'] = results['MIN_rolling_10'].fillna(0)
            results.drop(columns=['PLAYER_NAME', 'MIN_rolling_10'], errors='ignore', inplace=True)
            
            before = len(results)
            results = results[results['RECENT_MIN'] >= min_cut].copy()
            logger.info(f"Applied minutes threshold >= {min_cut}: {before} -> {len(results)}")

        # Filter to get today's likely active players (top performers)
        results = results.drop_duplicates(subset='Player_Name', keep='first')
        results = results.sort_values('Predicted_Points', ascending=False)
        
        # Apply initial calibration bias
        results = apply_bias(results)
        
        # Adjust predictions for teammates who are OUT
        # This boosts predictions for players whose teammates are injured
        if len(outs) > 0:
            # Use original processed df (already engineered) to access ONOFF features
            df_copy = df.copy()
            df_copy['GAME_DATE'] = pd.to_datetime(df_copy['GAME_DATE'])
            df_copy = df_copy.sort_values(['PLAYER_NAME', 'GAME_DATE'], ascending=[True, False])
            df_recent_per_player = df_copy.groupby('PLAYER_NAME').head(5).copy()
            
            results = adjust_predictions_for_absences(
                results, 
                outs, 
                df_recent_per_player,
                player_team_map
            )
        
        logger.info(f"\nGenerated {len(results)} player predictions")
        logger.info("\n" + "=" * 85)
        today_label = datetime.now().strftime('%Y-%m-%d')
        logger.info(f"NBA POINT PREDICTION PICKS FOR TODAY ({today_label})")
        logger.info("=" * 85)
        
        # Build approximate confidence intervals using rolling PTS std if present
        # Merge by player name to align with filtered results
        if 'PTS_rolling_10_std' in recent_df.columns and 'PLAYER_NAME' in recent_df.columns:
            std_df = recent_df[['PLAYER_NAME', 'PTS_rolling_10_std']].drop_duplicates(subset='PLAYER_NAME', keep='first')
            results = results.merge(std_df, left_on='Player_Name', right_on='PLAYER_NAME', how='left')
            results['PTS_STD10'] = results['PTS_rolling_10_std'].fillna(3.0)
            results['CI_LOW'] = results['Calibrated_Predicted_Points'] - 1.28 * results['PTS_STD10']
            results['CI_HIGH'] = results['Calibrated_Predicted_Points'] + 1.28 * results['PTS_STD10']
            results.drop(columns=['PLAYER_NAME', 'PTS_rolling_10_std'], errors='ignore', inplace=True)
        else:
            results['CI_LOW'] = results['Calibrated_Predicted_Points'] - 3.5
            results['CI_HIGH'] = results['Calibrated_Predicted_Points'] + 3.5

        # Realism caps: player-level priors (option A)
        try:
            ref_df = df.copy()
            if 'SEASON' in ref_df.columns and hasattr(config, 'CURRENT_SEASON') and config.CURRENT_SEASON in ref_df['SEASON'].unique():
                ref_df = ref_df[ref_df['SEASON'] == config.CURRENT_SEASON]
            agg = ref_df.groupby('PLAYER_NAME').agg(
                SEASON_AVG_PTS=('PTS', 'mean'),
                SEASON_STD_PTS=('PTS', 'std'),
                P95_PTS=('PTS', lambda x: np.nanpercentile(x, 95))
            ).reset_index()
            # Add 30-day rolling means for each player for fallback
            if 'GAME_DATE' in ref_df.columns and 'PLAYER_ID' in ref_df.columns:
                ref_df = ref_df.sort_values(['PLAYER_ID','GAME_DATE'])
                rolling30 = (
                    ref_df.groupby('PLAYER_ID')['PTS']
                    .transform(lambda x: x.rolling(30, min_periods=5).mean().shift(1))
                )
                ref_df['PTS_rolling30'] = rolling30
                pts30map = ref_df.groupby('PLAYER_NAME')['PTS_rolling30'].last().reset_index()
                agg = agg.merge(pts30map, on='PLAYER_NAME', how='left')
            results = results.merge(agg, left_on='Player_Name', right_on='PLAYER_NAME', how='left')
            results.drop(columns=['PLAYER_NAME'], inplace=True, errors='ignore')
            results['SEASON_STD_PTS'] = results['SEASON_STD_PTS'].fillna(5.0)
            results['SEASON_AVG_PTS'] = results['SEASON_AVG_PTS'].fillna(10.0)
            results['P95_PTS'] = results['P95_PTS'].fillna(results['SEASON_AVG_PTS'] + 2.2 * results['SEASON_STD_PTS'])
            results['PLAYER_CAP'] = np.minimum(results['P95_PTS'], results['SEASON_AVG_PTS'] + 2.2 * results['SEASON_STD_PTS'])
            # Priors: prefer 30D rolling mean if present, fallback to season avg
            if 'PTS_rolling30' in results.columns:
                player_prior = results['PTS_rolling30'].fillna(results['SEASON_AVG_PTS'])
            else:
                player_prior = results['SEASON_AVG_PTS']
            # Scale prior to predicted minutes if available (as per earlier logic)
            if 'PRED_MIN' in results.columns:
                season_rate = results['SEASON_AVG_PTS'] / 36.0
                base_pts = season_rate * results['PRED_MIN']
                player_prior = player_prior / 36.0 * results['PRED_MIN']
            else:
                base_pts = results['SEASON_AVG_PTS']
            capped = np.minimum(results['Calibrated_Predicted_Points'], results['PLAYER_CAP'])
            # Adaptive shrinkage
            ci_width = (results['CI_HIGH'] - results['CI_LOW']) if ('CI_HIGH' in results and 'CI_LOW' in results) else 8.0
            min_std = results['MIN_rolling_10_std'] if 'MIN_rolling_10_std' in results else pd.Series([2.0]*len(results))
            role_tier = results['ROLE_TIER'] if 'ROLE_TIER' in results else pd.Series(['ROLE']*len(results))
            w_model = (
                PRIORS_BLEND_K - (ci_width / PRIORS_UNCERT_CI_REF)*0.25 - (min_std / PRIORS_UNCERT_MIN_STD_REF)*0.25
            ).clip(lower=PRIORS_BLEND_MIN, upper=PRIORS_BLEND_K)
            role_mult = role_tier.map(PRIORS_ROLE_FACTOR).fillna(0.8)
            w_model = (w_model * role_mult).clip(lower=PRIORS_BLEND_MIN, upper=PRIORS_BLEND_K)
            results['Calibrated_Predicted_Points'] = w_model * capped + (1.0 - w_model) * player_prior
            results['W_MODEL'] = w_model
            # Stability-based CI first (preferred), then conformal fallback, else default
            try:
                # Compute half-width from stability index with role-aware scaling
                if 'PTS_STABILITY_INDEX' in results.columns:
                    base_hw = (1.15 * results['PTS_STABILITY_INDEX']).fillna(5.0)
                    # Role multipliers: bench wider, star tighter
                    role_tier = results['ROLE_TIER'] if 'ROLE_TIER' in results else pd.Series(['ROLE']*len(results))
                    role_mult_ci = role_tier.map({'STAR': 0.9, 'ROLE': 1.0, 'BENCH': 1.2}).fillna(1.0)
                    hw = (base_hw * role_mult_ci).clip(lower=3.0, upper=12.0)
                    results['CI_LOW'] = results['Calibrated_Predicted_Points'] - hw
                    results['CI_HIGH'] = results['Calibrated_Predicted_Points'] + hw
                else:
                    raise Exception('No stability index')
            except Exception:
                # Conformal fallback if available
                try:
                    label = 'Decomposed' if use_decomposed else ('TwoStage' if use_two_stage else 'XGBoost')
                    path = f"evaluations/conformal/{label}.json"
                    if os.path.exists(path):
                        with open(path, 'r') as f:
                            payload = json.load(f)
                        hw = float(payload.get('abs_residual_quantile', 5.0))
                        hw = max(3.0, min(12.0, hw))
                        results['CI_LOW'] = results['Calibrated_Predicted_Points'] - hw
                        results['CI_HIGH'] = results['Calibrated_Predicted_Points'] + hw
                    else:
                        raise Exception('No conformal file')
                except Exception:
                    # Final fallback: use rolling std or fixed band with clamp
                    if 'PTS_STD10' in results.columns:
                        hw = (1.28 * results['PTS_STD10']).clip(lower=3.0, upper=12.0)
                        results['CI_LOW'] = results['Calibrated_Predicted_Points'] - hw
                        results['CI_HIGH'] = results['Calibrated_Predicted_Points'] + hw
                    else:
                        results['CI_LOW'] = results['Calibrated_Predicted_Points'] - 5.0
                        results['CI_HIGH'] = results['Calibrated_Predicted_Points'] + 5.0
        except Exception as e:
            logger.warning(f"Realism caps step skipped: {e}")

        # Pace moderation: scale predictions by team pace ratio (0.9 - 1.1 clamp)
        try:
            # Approximate possessions per team-game from recent_df by TEAM mapping
            hist = df.copy()
            # Map team for historical rows using latest mapping (approximation)
            hist['TEAM_TRI'] = hist.get('PLAYER_NAME').map(player_team_map)
            team_game = hist.dropna(subset=['TEAM_TRI']).groupby(['TEAM_TRI', 'GAME_DATE']).agg(
                FGA_sum=('FGA', 'sum'),
                FTA_sum=('FTA', 'sum'),
                TOV_sum=('TOV', 'sum')
            ).reset_index()
            team_game['POSSESS'] = team_game['FGA_sum'] + 0.44 * team_game['FTA_sum'] + team_game['TOV_sum']
            league_mean_pace = team_game['POSSESS'].mean()
            team_pace = team_game.groupby('TEAM_TRI')['POSSESS'].mean().to_dict()
            # Attach pace factor by player's team
            results['PACE_FACTOR'] = results['TEAM'].map(lambda tri: team_pace.get(tri, league_mean_pace) / (league_mean_pace + 1e-6))
            results['PACE_FACTOR'] = results['PACE_FACTOR'].clip(lower=0.9, upper=1.1)
            results['Calibrated_Predicted_Points'] *= results['PACE_FACTOR']
            if 'PTS_STD10' in results.columns:
                results['CI_LOW'] = results['Calibrated_Predicted_Points'] - 1.28 * results['PTS_STD10']
                results['CI_HIGH'] = results['Calibrated_Predicted_Points'] + 1.28 * results['PTS_STD10']
        except Exception as e:
            logger.warning(f"Pace moderation skipped: {e}")

        # Team-level moderation: prevent team sums from exceeding recent norms
        try:
            # Build team recent scoring reference from historical data
            hist2 = df.copy()
            hist2['TEAM_TRI'] = hist2.get('PLAYER_NAME').map(player_team_map)
            team_daily = hist2.dropna(subset=['TEAM_TRI']).groupby(['TEAM_TRI', 'GAME_DATE'])['PTS'].sum().reset_index()
            team_ref = team_daily.groupby('TEAM_TRI').agg(
                TEAM_MEAN=('PTS', 'mean'),
                TEAM_STD=('PTS', 'std')
            ).reset_index()
            team_ref['TEAM_CAP'] = team_ref['TEAM_MEAN'] + 1.2 * team_ref['TEAM_STD'].fillna(0.0)
            team_ref_map = team_ref.set_index('TEAM_TRI')['TEAM_CAP'].to_dict()

            # Scale per game teams if over cap
            for game in todays_games:
                away_tri = game.get('awayTri', '')
                home_tri = game.get('homeTri', '')
                for tri in [away_tri, home_tri]:
                    if not tri:
                        continue
                    cap = team_ref_map.get(tri)
                    if cap is None:
                        continue
                    mask = results['TEAM'] == tri
                    team_sum = results.loc[mask, 'Calibrated_Predicted_Points'].sum()
                    if team_sum > cap and team_sum > 0:
                        scale = cap / team_sum
                        results.loc[mask, 'Calibrated_Predicted_Points'] *= scale
                        if 'PTS_STD10' in results.columns:
                            results.loc[mask, 'CI_LOW'] = results.loc[mask, 'Calibrated_Predicted_Points'] - 1.28 * results.loc[mask, 'PTS_STD10']
                            results.loc[mask, 'CI_HIGH'] = results.loc[mask, 'Calibrated_Predicted_Points'] + 1.28 * results.loc[mask, 'PTS_STD10']
        except Exception as e:
            logger.warning(f"Team-level moderation skipped: {e}")

        # Attach team abbreviation for each player (prefer live roster map)
        results['TEAM'] = results['Player_Name'].map(roster_map)
        missing_team_mask = results['TEAM'].isna()
        if missing_team_mask.any():
            results.loc[missing_team_mask, 'TEAM'] = results.loc[missing_team_mask, 'Player_Name'].map(player_team_map)

        # Display by game (filter players to participating teams)
        for game_num, game in enumerate(todays_games, 1):
            away_name = game.get('away', '')
            home_name = game.get('home', '')
            away_tri = game.get('awayTri', '')
            home_tri = game.get('homeTri', '')
            
            logger.info(f"\nGame {game_num}: {away_name} @ {home_name}")
            logger.info("-" * 60)
            
            # Filter predictions to players whose TEAM matches the game's tricodes
            if away_tri or home_tri:
                mask = results['TEAM'].isin([away_tri, home_tri])
                game_players = results[mask].sort_values('Calibrated_Predicted_Points', ascending=False).head(10)
            else:
                # Fallback: show top overall if tricodes missing
                game_players = results.head(10)
            
            shown = 0
            for _, row in game_players.iterrows():
                logger.info(f"  {row['Player_Name']:25s} - {row['Calibrated_Predicted_Points']:5.1f} pts  CI[{row['CI_LOW']:5.1f},{row['CI_HIGH']:5.1f}]")
                shown += 1
                if shown >= 3:
                    break
        
        logger.info("\n" + "=" * 85)
        logger.info("TOP 30 OVERALL POINT PREDICTIONS FOR TODAY'S GAMES")
        logger.info("=" * 85)
        
        for idx, row in results.head(30).iterrows():
            logger.info(f"  {idx+1:2d}. {row['Player_Name']:25s} - {row['Calibrated_Predicted_Points']:5.1f} pts  CI[{row['CI_LOW']:5.1f},{row['CI_HIGH']:5.1f}]  (raw {row['Predicted_Points']:5.1f})")
        
        logger.info("=" * 85)
        
        return results
    else:
        logger.error("Historical data not found. Please run 'python3 main.py collect' first.")
        return pd.DataFrame()

def save_daily_predictions(predictions_df, output_dir=None):
    """
    Save daily predictions with timestamp
    """
    if output_dir is None:
        output_dir = config.PREDICTIONS_DIR
    
    ensure_dir(output_dir)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{output_dir}/predictions_{timestamp}.csv"
    
    predictions_df.to_csv(filename, index=False)
    logger.info(f"Predictions saved to {filename}")
    
    return filename
