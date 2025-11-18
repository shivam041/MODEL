"""
Main orchestration script for NBA Points Prediction Model
Provides CLI for data collection, training, evaluation, and predictions
"""

import argparse
import pandas as pd
import numpy as np
import logging
import os

import config
from utils import setup_logging, ensure_dir, load_data, save_data

# Import modules
from data_collection import collect_all_seasons
from feature_engineering import engineer_features, prepare_training_data, split_train_test
from models import RFModel, XGBModel, LightGBMModel, CatBoostModel, NeuralNetworkModel, EnsembleModel, MinutesModel, RateModel, AttemptsModel, EffModel, LSTMEmbeddingModel
from optimization import OptunaOptimizer, retune_xgb_with_walkforward
from evaluation import comprehensive_evaluation
from predict import make_daily_predictions, save_daily_predictions
from schedule import get_todays_games, get_games_for_date
from injuries import get_actives_and_outs
# Add import for daily evaluation
try:
    from scripts.evaluate_daily import main as eval_daily_main
except Exception:
    eval_daily_main = None

logger = setup_logging()

def collect_data(args):
    """Collect data from NBA API"""
    logger.info("Starting data collection...")
    
    ensure_dir(config.DATA_DIR)
    ensure_dir(config.RAW_DATA_DIR)
    
    collect_all_seasons()
    
    logger.info("Data collection complete!")
    
    # Process the data
    logger.info("Processing and engineering features...")
    process_data()

def process_data():
    """Process raw data and engineer features"""
    raw_file = f"{config.RAW_DATA_DIR}/all_player_games.csv"
    team_file = f"{config.RAW_DATA_DIR}/all_team_games.csv"
    
    if not os.path.exists(raw_file):
        logger.error("Raw data not found")
        return
    
    logger.info("Loading raw data...")
    df = pd.read_csv(raw_file)
    team_df = None
    if os.path.exists(team_file):
        try:
            team_df = pd.read_csv(team_file)
            # Keep only columns we need for usage share
            keep_cols = []
            for c in ['GAME_ID', 'TEAM_ID', 'TEAM_ID_x', 'TEAM_ID_y', 'FGA', 'SEASON']:
                if c in team_df.columns:
                    keep_cols.append(c)
            team_df = team_df[keep_cols].copy()
            # Normalize TEAM_ID column name
            if 'TEAM_ID' not in team_df.columns:
                if 'TEAM_ID_x' in team_df.columns:
                    team_df.rename(columns={'TEAM_ID_x': 'TEAM_ID'}, inplace=True)
                elif 'TEAM_ID_y' in team_df.columns:
                    team_df.rename(columns={'TEAM_ID_y': 'TEAM_ID'}, inplace=True)
            team_df.rename(columns={'FGA': 'TEAM_FGA'}, inplace=True)
        except Exception as e:
            logger.warning(f"Failed to load/prepare team logs: {e}")
            team_df = None
    
    logger.info(f"Loaded {len(df)} game records")
    
    # If team data exists, merge TEAM_FGA onto player logs by GAME_ID + TEAM_ID
    if team_df is not None and 'GAME_ID' in df.columns:
        merge_keys = ['GAME_ID']
        if 'TEAM_ID' in df.columns and 'TEAM_ID' in team_df.columns:
            merge_keys.append('TEAM_ID')
        try:
            df = df.merge(team_df, on=merge_keys, how='left')
            logger.info("Merged team FGA into player logs for usage share features")
        except Exception as e:
            logger.warning(f"Could not merge team FGA: {e}")

    # Engineer features
    logger.info("Engineering features...")
    df_engineered = engineer_features(df)
    
    # Save processed data
    ensure_dir(config.PROCESSED_DATA_DIR)
    save_data(df_engineered, f"{config.PROCESSED_DATA_DIR}/engineered_features.csv")
    
    logger.info("Data processing complete!")

def train_lstm_embeddings(args):
    """Train LSTM embedding model separately before training main models."""
    logger.info("Starting LSTM embedding model training...")
    
    # Load processed data
    processed_file = f"{config.PROCESSED_DATA_DIR}/engineered_features.csv"
    
    if not os.path.exists(processed_file):
        logger.error("Processed data not found. Please run data collection and processing first.")
        return
    
    df = load_data(processed_file)
    logger.info(f"Loaded {len(df)} records")
    
    # Split data (same split as main models)
    train_df, val_df, test_df = split_train_test(
        df,
        config.TEST_SEASON,
        config.VALIDATION
    )
    
    logger.info(f"Train: {len(train_df)} samples")
    logger.info(f"Validation: {len(val_df)} samples")
    
    # Ensure sequences are created (they won't be in CSV, so always recreate)
    from feature_engineering import create_sequence_data
    logger.info("Creating sequences for LSTM training...")
    train_df = create_sequence_data(train_df)
    val_df = create_sequence_data(val_df)
    
    # Convert sequences to numpy arrays - stack into 3D array (N, T, F)
    train_seq_list = []
    for i, seq in enumerate(train_df['SEQUENCE'].values):
        if isinstance(seq, np.ndarray):
            if seq.shape == (config.LSTM_SEQUENCE_LENGTH, 6):
                train_seq_list.append(seq.astype(np.float32))
            else:
                logger.warning(f"Sequence {i} has wrong shape: {seq.shape}, expected ({config.LSTM_SEQUENCE_LENGTH}, 6)")
                train_seq_list.append(np.zeros((config.LSTM_SEQUENCE_LENGTH, 6), dtype=np.float32))
        else:
            # Handle case where sequence might be corrupted/string
            logger.warning(f"Sequence {i} invalid type: {type(seq)}, creating zero sequence")
            train_seq_list.append(np.zeros((config.LSTM_SEQUENCE_LENGTH, 6), dtype=np.float32))
    
    val_seq_list = []
    for i, seq in enumerate(val_df['SEQUENCE'].values):
        if isinstance(seq, np.ndarray):
            if seq.shape == (config.LSTM_SEQUENCE_LENGTH, 6):
                val_seq_list.append(seq.astype(np.float32))
            else:
                logger.warning(f"Val sequence {i} has wrong shape: {seq.shape}")
                val_seq_list.append(np.zeros((config.LSTM_SEQUENCE_LENGTH, 6), dtype=np.float32))
        else:
            logger.warning(f"Val sequence {i} invalid type: {type(seq)}")
            val_seq_list.append(np.zeros((config.LSTM_SEQUENCE_LENGTH, 6), dtype=np.float32))
    
    # Stack into 3D arrays: (N, sequence_length, 6)
    logger.info(f"Stacking {len(train_seq_list)} training sequences...")
    train_sequences = np.stack(train_seq_list, axis=0).astype(np.float32)
    val_sequences = np.stack(val_seq_list, axis=0).astype(np.float32) if len(val_seq_list) > 0 else None
    
    # Verify shapes
    expected_shape = (len(train_seq_list), config.LSTM_SEQUENCE_LENGTH, 6)
    if train_sequences.shape != expected_shape:
        raise ValueError(f"Invalid train_sequences shape: {train_sequences.shape}, expected {expected_shape}")
    if train_sequences.ndim != 3:
        raise ValueError(f"train_sequences must be 3D, got {train_sequences.ndim}D")
    
    logger.info(f"Train sequences shape: {train_sequences.shape}, dtype: {train_sequences.dtype}")
    if val_sequences is not None:
        logger.info(f"Val sequences shape: {val_sequences.shape}, dtype: {val_sequences.dtype}")
    
    # Prepare targets
    attempts_targets = ['FGA_PER_MIN_LAG', 'FG3A_PER_MIN_LAG', 'FTA_PER_MIN_LAG']
    efficiency_targets = ['FG_PCT_LAG', 'FG3_PCT_LAG', 'FT_PCT_LAG']
    
    y_attempts_train = {k: train_df[k].values for k in attempts_targets if k in train_df.columns}
    y_efficiency_train = {k: train_df[k].values for k in efficiency_targets if k in train_df.columns}
    
    y_attempts_val = {k: val_df[k].values for k in attempts_targets if k in val_df.columns} if len(val_df) > 0 else None
    y_efficiency_val = {k: val_df[k].values for k in efficiency_targets if k in val_df.columns} if len(val_df) > 0 else None
    
    # Initialize and train LSTM model
    lstm_model = LSTMEmbeddingModel()
    
    try:
        lstm_model.train(
            train_sequences,
            y_attempts_train,
            y_efficiency_train,
            X_val=val_sequences if len(val_df) > 0 else None,
            y_attempts_val=y_attempts_val,
            y_efficiency_val=y_efficiency_val,
            verbose=1
        )
        
        # Save model
        lstm_path = f"{config.MODELS_DIR}/lstm_embeddings.keras"
        lstm_model.save(lstm_path)
        logger.info(f"LSTM model saved to {lstm_path}")
        
    except Exception as e:
        logger.error(f"LSTM training failed: {e}", exc_info=True)
        raise

def train_models(args):
    """Train all models"""
    logger.info("Starting model training...")
    
    # Load processed data
    processed_file = f"{config.PROCESSED_DATA_DIR}/engineered_features.csv"
    
    if not os.path.exists(processed_file):
        logger.error("Processed data not found. Please run data collection first.")
        return
    
    df = load_data(processed_file)
    logger.info(f"Loaded {len(df)} records")
    
    # Split data
    train_df, val_df, test_df = split_train_test(
        df, 
        config.TEST_SEASON, 
        config.VALIDATION
    )
    
    # Load or train LSTM model
    lstm_path = f"{config.MODELS_DIR}/lstm_embeddings.keras"
    lstm_model = None
    if os.path.exists(lstm_path):
        logger.info(f"Loading pre-trained LSTM model from {lstm_path}")
        try:
            lstm_model = LSTMEmbeddingModel()
            lstm_model.load(lstm_path)
        except Exception as e:
            logger.warning(f"Failed to load LSTM model: {e}. Training new one...")
            train_lstm_embeddings(args)
            lstm_model = LSTMEmbeddingModel()
            lstm_model.load(lstm_path)
    else:
        logger.info("LSTM model not found. Training new one...")
        train_lstm_embeddings(args)
        lstm_model = LSTMEmbeddingModel()
        lstm_model.load(lstm_path)
    
    # Prepare features with LSTM embeddings
    train_df, feature_cols = prepare_training_data(train_df, lstm_model=lstm_model)
    
    # Handle empty validation/test sets
    if len(val_df) > 0:
        val_df, _ = prepare_training_data(val_df, lstm_model=lstm_model)
    else:
        logger.warning("Validation set is empty. Skipping validation data preparation.")
        val_df = pd.DataFrame()
    
    if len(test_df) > 0:
        test_df, _ = prepare_training_data(test_df, lstm_model=lstm_model)
    else:
        logger.warning("Test set is empty. Skipping test data preparation.")
        test_df = pd.DataFrame()
    
    # Extract X and y
    X_train = train_df[feature_cols]
    y_train = train_df['PTS']
    
    # Handle empty validation/test sets
    if len(val_df) > 0:
        X_val = val_df[feature_cols]
        y_val = val_df['PTS']
    else:
        # Create empty DataFrames/Series with correct columns/index
        X_val = pd.DataFrame(columns=feature_cols)
        y_val = pd.Series(dtype=float)
    
    if len(test_df) > 0:
        X_test = test_df[feature_cols]
        y_test = test_df['PTS']
    else:
        # Create empty DataFrames/Series with correct columns/index
        X_test = pd.DataFrame(columns=feature_cols)
        y_test = pd.Series(dtype=float)
    
    logger.info(f"Training data: {X_train.shape}")
    logger.info(f"Validation data: {X_val.shape}")
    logger.info(f"Test data: {X_test.shape}")
    
    # Train models
    models = {}
    
    # Random Forest
    logger.info("\n=== Training Random Forest ===")
    rf_model = RFModel(random_state=config.RANDOM_SEED)
    rf_model.train(X_train, y_train, X_val, y_val)
    models['RandomForest'] = rf_model
    rf_model.save(f"{config.MODELS_DIR}/random_forest.joblib")
    
    # XGBoost
    logger.info("\n=== Training XGBoost ===")
    xgb_model = XGBModel(random_state=config.RANDOM_SEED)
    xgb_model.train(X_train, y_train, X_val, y_val)
    models['XGBoost'] = xgb_model
    xgb_model.save(f"{config.MODELS_DIR}/xgboost.joblib")
    
    # LightGBM
    logger.info("\n=== Training LightGBM ===")
    lgbm_model = LightGBMModel(random_state=config.RANDOM_SEED)
    lgbm_model.train(X_train, y_train, X_val, y_val)
    models['LightGBM'] = lgbm_model
    lgbm_model.save(f"{config.MODELS_DIR}/lightgbm.joblib")
    
    # CatBoost
    logger.info("\n=== Training CatBoost ===")
    cat_model = CatBoostModel(random_seed=config.RANDOM_SEED)
    cat_model.train(X_train, y_train, X_val, y_val)
    models['CatBoost'] = cat_model
    cat_model.save(f"{config.MODELS_DIR}/catboost.joblib")
    
    # Neural Network (if available)
    try:
        logger.info("\n=== Training Neural Network ===")
        nn_model = NeuralNetworkModel(input_dim=X_train.shape[1])
        nn_model.train(X_train, y_train, X_val, y_val)
        models['NeuralNetwork'] = nn_model
        nn_model.save(f"{config.MODELS_DIR}/neural_network.joblib")
    except Exception as e:
        logger.warning(f"Skipping Neural Network: {e}")
    
    # Ensemble
    logger.info("\n=== Training Ensemble ===")
    ensemble_models = [rf_model, xgb_model, lgbm_model, cat_model]
    ensemble = EnsembleModel(ensemble_models)
    ensemble.train(X_train, y_train, X_val, y_val)
    models['Ensemble'] = ensemble
    ensemble.save(f"{config.MODELS_DIR}/ensemble.joblib")

    # Two-stage: Minutes and Rate models (simple training on same split)
    try:
        logger.info("\n=== Training Minutes Model (Stage A) ===")
        # Target: minutes next game approximated by current minutes rolling mean
        if 'MIN_rolling_10' in train_df.columns:
            y_min_train = train_df['MIN_rolling_10']
            y_min_val = val_df['MIN_rolling_10']
        else:
            y_min_train = train_df['MIN'] if 'MIN' in train_df.columns else y_train
            y_min_val = val_df.get('MIN', y_val)
        min_model = MinutesModel()
        min_model.train(X_train, y_min_train, X_val, y_min_val)
        min_model.save(f"{config.MODELS_DIR}/minutes_model.joblib")

        logger.info("\n=== Training Rate Model (Stage B) ===")
        # Target: points per minute lagged proxy
        y_rate_train = (train_df['PTS'] / (train_df['MIN'] + 1e-3)) if 'MIN' in train_df.columns else y_train
        y_rate_val = (val_df['PTS'] / (val_df['MIN'] + 1e-3)) if 'MIN' in val_df.columns else y_val
        rate_model = RateModel()
        rate_model.train(X_train, y_rate_train, X_val, y_rate_val)
        rate_model.save(f"{config.MODELS_DIR}/rate_model.joblib")
    except Exception as e:
        logger.warning(f"Two-stage models training skipped: {e}")
    
    # --- Train AttemptsModel ---
    try:
        logger.info("\n=== Training AttemptsModel (FGA/3A/FTA per min, lagged) ===")
        attempts_targets = ["FGA_PER_MIN_LAG", "FG3A_PER_MIN_LAG", "FTA_PER_MIN_LAG"]
        y_train_attempts = {k: train_df[k] for k in attempts_targets if k in train_df}
        y_val_attempts = {k: val_df[k] for k in attempts_targets if k in val_df}
        attempts_model = AttemptsModel()
        attempts_model.train(X_train, y_train_attempts, X_val, y_val_attempts)
        attempts_model.save(f"{config.MODELS_DIR}/attempts_model")
        # Segmented by ROLE_TIER and POS
        if 'ROLE_TIER' in train_df.columns and 'POS' in train_df.columns:
            roles = ['STAR','ROLE','BENCH']
            poses = ['G','W','F','C','UNK']
            for r in roles:
                for p in poses:
                    seg_mask_train = (train_df['ROLE_TIER']==r) & (train_df['POS']==p)
                    seg_mask_val = (val_df['ROLE_TIER']==r) & (val_df['POS']==p)
                    if seg_mask_train.sum() >= 500 and seg_mask_val.sum() >= 50:
                        logger.info(f"Training AttemptsModel segment {r}_{p}: {seg_mask_train.sum()} samples")
                        X_tr = X_train[seg_mask_train]
                        X_vl = X_val[seg_mask_val]
                        y_tr = {k: train_df.loc[seg_mask_train, k] for k in attempts_targets}
                        y_vl = {k: val_df.loc[seg_mask_val, k] for k in attempts_targets}
                        seg_model = AttemptsModel()
                        seg_model.train(X_tr, y_tr, X_vl, y_vl)
                        seg_model.save(f"{config.MODELS_DIR}/attempts_model_{r}_{p}")
    except Exception as e:
        logger.warning(f"AttemptsModel training failed: {e}")
    # --- Train EffModel ---
    try:
        logger.info("\n=== Training EffModel (FG/3P/FT %, lagged) ===")
        eff_targets = ["FG_PCT_LAG", "FG3_PCT_LAG", "FT_PCT_LAG"]
        y_train_eff = {k: train_df[k] for k in eff_targets if k in train_df}
        y_val_eff = {k: val_df[k] for k in eff_targets if k in val_df}
        eff_model = EffModel()
        eff_model.train(X_train, y_train_eff, X_val, y_val_eff)
        eff_model.save(f"{config.MODELS_DIR}/eff_model")
        # Segmented models
        if 'ROLE_TIER' in train_df.columns and 'POS' in train_df.columns:
            roles = ['STAR','ROLE','BENCH']
            poses = ['G','W','F','C','UNK']
            for r in roles:
                for p in poses:
                    seg_mask_train = (train_df['ROLE_TIER']==r) & (train_df['POS']==p)
                    seg_mask_val = (val_df['ROLE_TIER']==r) & (val_df['POS']==p)
                    if seg_mask_train.sum() >= 500 and seg_mask_val.sum() >= 50:
                        logger.info(f"Training EffModel segment {r}_{p}: {seg_mask_train.sum()} samples")
                        X_tr = X_train[seg_mask_train]
                        X_vl = X_val[seg_mask_val]
                        y_tr = {k: train_df.loc[seg_mask_train, k] for k in eff_targets}
                        y_vl = {k: val_df.loc[seg_mask_val, k] for k in eff_targets}
                        seg_model = EffModel()
                        seg_model.train(X_tr, y_tr, X_vl, y_vl)
                        seg_model.save(f"{config.MODELS_DIR}/eff_model_{r}_{p}")
    except Exception as e:
        logger.warning(f"EffModel training failed: {e}")
    # --- Optional segmented MinutesModel ---
    try:
        if 'ROLE_TIER' in train_df.columns and 'POS' in train_df.columns:
            roles = ['STAR','ROLE','BENCH']
            poses = ['G','W','F','C','UNK']
            for r in roles:
                for p in poses:
                    seg_mask_train = (train_df['ROLE_TIER']==r) & (train_df['POS']==p)
                    seg_mask_val = (val_df['ROLE_TIER']==r) & (val_df['POS']==p)
                    if seg_mask_train.sum() >= 500 and seg_mask_val.sum() >= 50:
                        logger.info(f"Training MinutesModel segment {r}_{p}: {seg_mask_train.sum()} samples")
                        X_tr = X_train[seg_mask_train]
                        X_vl = X_val[seg_mask_val]
                        if 'MIN_rolling_10' in train_df.columns:
                            y_min_tr = train_df.loc[seg_mask_train, 'MIN_rolling_10']
                            y_min_vl = val_df.loc[seg_mask_val, 'MIN_rolling_10']
                        else:
                            y_min_tr = train_df.loc[seg_mask_train, 'MIN'] if 'MIN' in train_df.columns else y_train[seg_mask_train]
                            y_min_vl = val_df.loc[seg_mask_val, 'MIN'] if 'MIN' in val_df.columns else y_val[seg_mask_val]
                        seg_min = MinutesModel()
                        seg_min.train(X_tr, y_min_tr, X_vl, y_min_vl)
                        seg_min.save(f"{config.MODELS_DIR}/minutes_model_{r}_{p}.joblib")
    except Exception as e:
        logger.warning(f"Segmented MinutesModel training failed: {e}")
    
    # Save feature columns for later use
    feature_df = pd.DataFrame({'feature': feature_cols})
    save_data(feature_df, f"{config.MODELS_DIR}/feature_columns.csv")
    
    logger.info("Model training complete!")

def evaluate(args):
    """Evaluate all trained models"""
    logger.info("Starting model evaluation...")
    
    # Load test data
    processed_file = f"{config.PROCESSED_DATA_DIR}/engineered_features.csv"
    df = load_data(processed_file)
    
    train_df, val_df, test_df = split_train_test(
        df, config.TEST_SEASON, config.VALIDATION
    )
    
    # If test set is empty (no 2023-24 data), use validation set
    if len(test_df) == 0:
        logger.warning("Test set is empty. Using validation set for evaluation.")
        test_df = val_df

    # Load LSTM model to ensure feature parity with training (embeddings present)
    lstm_model = None
    lstm_path = f"{config.MODELS_DIR}/lstm_embeddings.keras"
    if os.path.exists(lstm_path):
        try:
            from models import LSTMEmbeddingModel
            lstm_model = LSTMEmbeddingModel()
            lstm_model.load(lstm_path)
        except Exception as e:
            logger.warning(f"Failed to load LSTM model for evaluation: {e}. Proceeding without embeddings.")
    else:
        logger.warning("LSTM model not found for evaluation. Proceeding without embeddings.")
    
    # Prepare features with same pipeline used in training
    _, feature_cols = prepare_training_data(train_df, lstm_model=lstm_model)
    test_df, _ = prepare_training_data(test_df, lstm_model=lstm_model)
    
    # Guard for empty test set
    if len(test_df) == 0:
        logger.error("Evaluation set is empty after preparation. Collect another season or change split.")
        return
    
    X_test = test_df[feature_cols]
    y_test = test_df['PTS']
    
    # Load feature columns
    feature_df = pd.read_csv(f"{config.MODELS_DIR}/feature_columns.csv")
    feature_names = feature_df['feature'].tolist()
    
    # Evaluate each model
    model_files = {
        'RandomForest': f"{config.MODELS_DIR}/random_forest.joblib",
        'XGBoost': f"{config.MODELS_DIR}/xgboost.joblib",
        'LightGBM': f"{config.MODELS_DIR}/lightgbm.joblib",
        'CatBoost': f"{config.MODELS_DIR}/catboost.joblib",
        'Ensemble': f"{config.MODELS_DIR}/ensemble.joblib"
    }
    
    results = {}
    
    for model_name, model_file in model_files.items():
        if os.path.exists(model_file):
            logger.info(f"\n=== Evaluating {model_name} ===")
            
            # Load model
            if model_name == 'Ensemble':
                # Load component models
                rf = RFModel()
                rf.load(f"{config.MODELS_DIR}/random_forest.joblib")
                xgb_model = XGBModel()
                xgb_model.load(f"{config.MODELS_DIR}/xgboost.joblib")
                lgbm = LightGBMModel()
                lgbm.load(f"{config.MODELS_DIR}/lightgbm.joblib")
                cat = CatBoostModel()
                cat.load(f"{config.MODELS_DIR}/catboost.joblib")
                
                model = EnsembleModel([rf, xgb_model, lgbm, cat])
            else:
                # Determine model class
                if model_name == 'RandomForest':
                    model = RFModel()
                elif model_name == 'XGBoost':
                    model = XGBModel()
                elif model_name == 'LightGBM':
                    model = LightGBMModel()
                elif model_name == 'CatBoost':
                    model = CatBoostModel()
                
                model.load(model_file)
            
            # Evaluate
            metrics, predictions = comprehensive_evaluation(
                model, X_test, y_test, feature_names, model_name, test_df
            )
            results[model_name] = metrics
    
    # Summary
    logger.info("\n=== MODEL COMPARISON SUMMARY ===")
    summary_df = pd.DataFrame(results).T
    logger.info(f"\n{summary_df}")
    
    # Save summary
    ensure_dir("evaluations")
    summary_df.to_csv("evaluations/model_comparison.csv")

def predict(args):
    """Generate daily predictions"""
    logger.info("Generating daily predictions...")
    
    # Load XGBoost model (best performer)
    xgb_model = XGBModel()
    xgb_model.load(f"{config.MODELS_DIR}/xgboost.joblib")
    
    # Load feature columns
    feature_df = pd.read_csv(f"{config.MODELS_DIR}/feature_columns.csv")
    feature_names = feature_df['feature'].tolist()
    
    # Optional date override for schedule/injuries
    if getattr(args, 'date', None):
        os.environ['PREDICT_DATE'] = args.date
    predictions = make_daily_predictions(xgb_model, feature_names)
    
    if not predictions.empty:
        save_daily_predictions(predictions)
        logger.info("Daily predictions complete!")
    else:
        logger.warning("No predictions generated")

def lineup(args):
    """Print today's games and current actives/outs (best-effort)."""
    logger.info("Today's NBA lineup snapshot")
    games = get_games_for_date(getattr(args, 'date', None))
    if not games:
        logger.warning("No games found from schedule feed")
    else:
        for i, g in enumerate(games, 1):
            logger.info(f"{i}. {g.get('awayTeam','')} @ {g.get('homeTeam','')}  {g.get('tipoffZ','')}")

    from injuries import get_todays_status
    
    status_map, starters = get_todays_status()
    outs = {n: s for n, s in status_map.items() if s == 'OUT'}
    questionable = {n: s for n, s in status_map.items() if s == 'QUESTIONABLE'}
    actives = set(starters)
    actives.update({n for n, s in status_map.items() if s in ('AVAILABLE', 'PROBABLE')})
    
    logger.info(f"\n{'='*80}")
    logger.info("INJURY STATUS")
    logger.info(f"{'='*80}")
    logger.info(f"OUT: {len(outs)} players")
    if outs:
        for n in list(sorted(outs.keys()))[:25]:
            logger.info(f"  - {n}")
    if len(outs) > 25:
        logger.info(f"  ... and {len(outs)-25} more")
    logger.info(f"\nQUESTIONABLE: {len(questionable)} players")
    if questionable:
        for n in list(sorted(questionable.keys()))[:15]:
            logger.info(f"  - {n}")
    logger.info(f"\nACTIVE/PROBABLE: {len(actives)} players")
    logger.info(f"{'='*80}")

def optimize(args):
    """Run hyperparameter optimization"""
    logger.info("Starting hyperparameter optimization...")
    
    # This would load data, split, and optimize each model
    # For now, this is a placeholder
    logger.warning("Optimization feature not yet fully implemented")

def retune(args):
    """
    Retune XGBoost with walk-forward CV on processed dataset and save new model.
    """
    logger.info("Starting retune with walk-forward CV for XGBoost...")
    processed_file = f"{config.PROCESSED_DATA_DIR}/engineered_features.csv"
    if not os.path.exists(processed_file):
        logger.error("Processed data not found. Run process first.")
        return
    df = pd.read_csv(processed_file)
    best, best_mae = retune_xgb_with_walkforward(df, n_trials=40)
    # Re-train with best params
    from models import XGBModel
    df_proc, feature_cols = prepare_training_data(df)
    X = df_proc[feature_cols]
    y = df_proc['PTS']
    model = XGBModel(
        n_estimators=best['n_estimators'],
        max_depth=best['max_depth'],
        learning_rate=best['learning_rate']
    )
    # Simple train on full set (or could do final split)
    model.train(X, y)
    model.save(f"{config.MODELS_DIR}/xgboost.joblib")
    # Save feature columns
    feature_df = pd.DataFrame({'feature': feature_cols})
    save_data(feature_df, f"{config.MODELS_DIR}/feature_columns.csv")
    logger.info("Retune complete and model saved.")

def main():
    parser = argparse.ArgumentParser(description='NBA Points Prediction Model')
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Collect command
    collect_parser = subparsers.add_parser('collect', help='Collect data from NBA API')
    
    # Process command
    process_parser = subparsers.add_parser('process', help='Process raw data and engineer features')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train models')
    
    # Train LSTM command
    train_lstm_parser = subparsers.add_parser('train-lstm', help='Train LSTM embedding model')
    
    # Evaluate command
    eval_parser = subparsers.add_parser('evaluate', help='Evaluate models')
    
    # Predict command
    predict_parser = subparsers.add_parser('predict', help='Generate daily predictions')
    predict_parser.add_argument('--date', help='ET date YYYY-MM-DD for schedule/injuries', required=False)
    
    # Optimize command
    optimize_parser = subparsers.add_parser('optimize', help='Optimize hyperparameters')
    retune_parser = subparsers.add_parser('retune', help='Walk-forward CV retune for XGBoost')
    lineup_parser = subparsers.add_parser('lineup', help="Show today's games and actives")
    lineup_parser.add_argument('--date', help='ET date YYYY-MM-DD override', required=False)
    # evaluate-daily command
    evaldaily_parser = subparsers.add_parser('evaluate-daily', help='Backtest predictions vs actuals for a given date')
    evaldaily_parser.add_argument('--date', required=True, help='ET date YYYY-MM-DD')
    evaldaily_parser.add_argument('--pred', required=True, help='Predictions CSV path')
    
    args = parser.parse_args()
    
    ensure_dir(config.MODELS_DIR)
    ensure_dir(config.PREDICTIONS_DIR)
    
    if args.command == 'collect':
        collect_data(args)
    elif args.command == 'process':
        process_data()
    elif args.command == 'train':
        train_models(args)
    elif args.command == 'train-lstm':
        train_lstm_embeddings(args)
    elif args.command == 'evaluate':
        evaluate(args)
    elif args.command == 'predict':
        predict(args)
    elif args.command == 'optimize':
        optimize(args)
    elif args.command == 'retune':
        retune(args)
    elif args.command == 'lineup':
        lineup(args)
    elif args.command == 'evaluate-daily':
        if eval_daily_main is None:
            logger.error('scripts.evaluate_daily not available')
        else:
            # Reuse the module entrypoint
            import sys
            sys.argv = ['evaluate_daily.py', '--date', args.date, '--pred', args.pred]
            eval_daily_main()
    else:
        parser.print_help()

if __name__ == "__main__":
    main()

