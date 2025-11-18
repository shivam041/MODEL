"""
Model evaluation and visualization module
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import config
import os
from models import evaluate_model
from utils import ensure_dir, setup_logging
import json

logger = setup_logging()

def calculate_metrics(y_true, y_pred):
    """
    Calculate comprehensive metrics
    """
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    
    # Mean Absolute Percentage Error
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 0.001))) * 100
    
    # Percentage within 3 points
    within_3 = np.mean(np.abs(y_true - y_pred) <= 3) * 100
    
    return {
        'MAE': mae,
        'RMSE': rmse,
        'R²': r2,
        'MAPE': mape,
        'Within 3 Points %': within_3
    }

def over_10_overpred(y_true, y_pred):
    import numpy as np
    diff = np.array(y_pred) - np.array(y_true) - 10.0
    diff = np.maximum(0.0, diff)
    return float(np.mean(diff))

def team_sum_error(df_test, y_true, y_pred):
    try:
        if not {'GAME_ID','TEAM_ID'}.issubset(df_test.columns):
            return None
        tmp = df_test[['GAME_ID','TEAM_ID']].copy()
        tmp['y_true'] = y_true
        tmp['y_pred'] = y_pred
        g = tmp.groupby(['GAME_ID','TEAM_ID']).sum()
        return float(np.mean(np.abs(g['y_pred'] - g['y_true'])))
    except Exception:
        return None

def evaluate_model_performance(model, X_test, y_test, model_name):
    """
    Comprehensive model evaluation
    """
    logger.info(f"Evaluating {model_name}...")
    
    # Get predictions
    predictions = model.predict(X_test)
    
    # Calculate metrics
    metrics = calculate_metrics(y_test, predictions)
    
    logger.info(f"{model_name} Test Metrics:")
    for metric, value in metrics.items():
        logger.info(f"  {metric}: {value:.3f}")
    
    return metrics, predictions

def create_residual_plot(y_true, y_pred, title, save_path=None):
    """
    Create residual plot
    """
    residuals = y_true - y_pred
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Residual vs Predicted
    ax1.scatter(y_pred, residuals, alpha=0.5)
    ax1.axhline(y=0, color='r', linestyle='--')
    ax1.set_xlabel('Predicted Points')
    ax1.set_ylabel('Residuals')
    ax1.set_title(f'{title} - Residuals vs Predicted')
    ax1.grid(True, alpha=0.3)
    
    # Residual distribution
    ax2.hist(residuals, bins=30, edgecolor='black')
    ax2.set_xlabel('Residuals')
    ax2.set_ylabel('Frequency')
    ax2.set_title(f'{title} - Residual Distribution')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path)
        logger.info(f"Residual plot saved to {save_path}")
    
    plt.close()

def create_prediction_vs_actual(y_true, y_pred, title, save_path=None):
    """
    Create prediction vs actual plot
    """
    plt.figure(figsize=(10, 8))
    
    plt.scatter(y_true, y_pred, alpha=0.5)
    
    # Perfect prediction line
    min_val = min(min(y_true), min(y_pred))
    max_val = max(max(y_true), max(y_pred))
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfect Prediction')
    
    plt.xlabel('Actual Points')
    plt.ylabel('Predicted Points')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path)
        logger.info(f"Prediction plot saved to {save_path}")
    
    plt.close()

def analyze_by_player_tier(df, y_true, y_pred):
    """
    Analyze predictions by player tier
    """
    # Define tiers based on average points
    avg_points = df.groupby('PLAYER_NAME')['PTS'].mean().sort_values(ascending=False)
    
    # Top 20% are stars, next 40% are role players, bottom 40% are bench
    n_stars = int(len(avg_points) * 0.2)
    n_role = int(len(avg_points) * 0.4)
    
    stars = set(avg_points[:n_stars].index)
    role_players = set(avg_points[n_stars:n_stars+n_role].index)
    bench = set(avg_points[n_stars+n_role:].index)
    
    df_copy = df.copy()
    df_copy['TIER'] = df_copy['PLAYER_NAME'].apply(
        lambda x: 'STAR' if x in stars 
        else 'ROLE_PLAYER' if x in role_players 
        else 'BENCH'
    )
    
    tiers_metrics = {}
    for tier in ['STAR', 'ROLE_PLAYER', 'BENCH']:
        tier_mask = df_copy['TIER'] == tier
        if tier_mask.sum() > 0:
            tier_y_true = y_true[tier_mask]
            tier_y_pred = y_pred[tier_mask]
            tiers_metrics[tier] = calculate_metrics(tier_y_true, tier_y_pred)
    
    return tiers_metrics

def get_feature_importance(model, feature_names):
    """
    Extract feature importance from model
    """
    importance_dict = {}
    
    if hasattr(model, 'feature_importances_'):
        # Tree-based models
        importances = model.feature_importances_
        importance_dict = dict(zip(feature_names, importances))
    
    elif hasattr(model, 'model') and hasattr(model.model, 'feature_importances_'):
        # Wrapped models
        importances = model.model.feature_importances_
        importance_dict = dict(zip(feature_names, importances))
    
    return importance_dict

def plot_feature_importance(model, feature_names, top_n=20, save_path=None):
    """
    Plot top N most important features
    """
    importance_dict = get_feature_importance(model, feature_names)
    
    if not importance_dict:
        logger.warning("Could not extract feature importance for this model type")
        return
    
    # Sort by importance
    sorted_importance = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
    
    # Take top N
    top_features = sorted_importance[:top_n]
    
    features, importances = zip(*top_features)
    
    plt.figure(figsize=(10, 8))
    plt.barh(range(len(features)), importances)
    plt.yticks(range(len(features)), features)
    plt.xlabel('Importance')
    plt.title(f'Top {top_n} Feature Importances')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    
    if save_path:
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path)
        logger.info(f"Feature importance plot saved to {save_path}")
    
    plt.close()

def _save_conformal_quantiles(model_name: str, residuals: np.ndarray, out_dir: str = "evaluations/conformal", alpha: float = 0.2):
    try:
        ensure_dir(out_dir)
        abs_res = np.abs(residuals)
        q = np.quantile(abs_res, 1.0 - alpha)
        payload = {
            'alpha': alpha,
            'abs_residual_quantile': float(q),
            'n': int(len(residuals))
        }
        with open(f"{out_dir}/{model_name}.json", 'w') as f:
            json.dump(payload, f)
        logger.info(f"Saved conformal quantile for {model_name}: q={q:.3f}")
    except Exception as e:
        logger.warning(f"Failed to save conformal quantiles: {e}")

def comprehensive_evaluation(model, X_test, y_test, feature_names, model_name, df_test=None):
    """
    Comprehensive evaluation with all metrics and visualizations
    """
    logger.info(f"Starting comprehensive evaluation for {model_name}...")
    
    # Evaluate metrics
    metrics, predictions = evaluate_model_performance(model, X_test, y_test, model_name)
    
    # Save conformal residuals quantile (80% interval default)
    try:
        residuals = y_test - predictions
        _save_conformal_quantiles(model_name, residuals)
    except Exception:
        pass
    
    # Create visualizations directory
    viz_dir = f"evaluations/{model_name}"
    ensure_dir(viz_dir)
    
    # Residual plot
    create_residual_plot(
        y_test, predictions, 
        f"{model_name} - Residual Analysis",
        save_path=f"{viz_dir}/residuals.png"
    )
    
    # Prediction vs Actual plot
    create_prediction_vs_actual(
        y_test, predictions,
        f"{model_name} - Predictions vs Actual",
        save_path=f"{viz_dir}/predictions_vs_actual.png"
    )
    
    # Feature importance
    plot_feature_importance(
        model, feature_names,
        save_path=f"{viz_dir}/feature_importance.png"
    )
    
    # Tier analysis
    if df_test is not None:
        tiers_metrics = analyze_by_player_tier(df_test, y_test, predictions)
        
        logger.info("\nPerformance by Player Tier:")
        for tier, tier_metrics in tiers_metrics.items():
            logger.info(f"\n{tier}:")
            for metric, value in tier_metrics.items():
                logger.info(f"  {metric}: {value:.3f}")
    
    # Save metrics to file
    metrics_df = pd.DataFrame([metrics])
    metrics_df.to_csv(f"{viz_dir}/metrics.csv", index=False)
    # Extra diagnostics
    try:
        o10 = over_10_overpred(y_test, predictions)
        logger.info(f"Over-10 overprediction metric: {o10:.3f}")
        if df_test is not None:
            tse = team_sum_error(df_test, y_test, predictions)
            if tse is not None:
                logger.info(f"Team sum error (avg abs): {tse:.3f}")
    except Exception:
        pass
    
    logger.info(f"Evaluation complete for {model_name}")
    
    return metrics, predictions

def walk_forward_cv_evaluation(model, df, feature_cols, n_splits=5):
    """
    Walk-forward cross-validation evaluation
    Splits data chronologically to avoid data leakage
    """
    from feature_engineering import prepare_training_data
    import numpy as np
    
    logger.info(f"Starting walk-forward CV evaluation ({n_splits} folds)...")
    
    df = df.copy()
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    df = df.sort_values('GAME_DATE')
    
    # Get date splits
    dates = sorted(df['GAME_DATE'].unique())
    split_size = len(dates) // (n_splits + 1)
    
    cv_metrics = []
    
    for fold in range(1, n_splits + 1):
        split_idx = fold * split_size
        
        train_dates = dates[:split_idx]
        test_dates = dates[split_idx:split_idx + split_size] if split_idx + split_size < len(dates) else dates[split_idx:]
        
        train_df = df[df['GAME_DATE'].isin(train_dates)].copy()
        test_df = df[df['GAME_DATE'].isin(test_dates)].copy()
        
        if len(test_df) == 0:
            continue
        
        logger.info(f"\nFold {fold}/{n_splits}: Train dates: {train_dates[0]} to {train_dates[-1]}, Test dates: {test_dates[0]} to {test_dates[-1]}")
        
        # Prepare data
        train_df, _ = prepare_training_data(train_df)
        test_df, _ = prepare_training_data(test_df)
        
        # Ensure same features
        common_features = list(set(feature_cols) & set(train_df.columns) & set(test_df.columns))
        
        X_train = train_df[common_features]
        y_train = train_df['PTS']
        X_test = test_df[common_features]
        y_test = test_df['PTS']
        
        # Train and predict
        try:
            model.train(X_train, y_train)
            predictions = model.predict(X_test)
            
            fold_metrics = calculate_metrics(y_test, predictions)
            fold_metrics['fold'] = fold
            fold_metrics['n_train'] = len(train_df)
            fold_metrics['n_test'] = len(test_df)
            cv_metrics.append(fold_metrics)
            
            logger.info(f"  Fold {fold} MAE: {fold_metrics['MAE']:.3f}, RMSE: {fold_metrics['RMSE']:.3f}, R²: {fold_metrics['R²']:.3f}")
        except Exception as e:
            logger.warning(f"  Fold {fold} failed: {e}")
            continue
    
    if cv_metrics:
        # Average metrics
        avg_metrics = {}
        for key in cv_metrics[0].keys():
            if key != 'fold':
                avg_metrics[key] = np.mean([m[key] for m in cv_metrics])
        
        logger.info(f"\n{'='*60}")
        logger.info("WALK-FORWARD CV SUMMARY")
        logger.info(f"{'='*60}")
        for metric, value in avg_metrics.items():
            logger.info(f"  {metric}: {value:.3f}")
        logger.info(f"{'='*60}")
        
        return pd.DataFrame(cv_metrics), avg_metrics
    else:
        logger.warning("No CV folds completed successfully")
        return pd.DataFrame(), {}

