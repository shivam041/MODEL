"""
Online calibration overlay for point predictions.

Implements a simple per-player rolling bias correction:
  calibrated_pred = raw_pred + bias

Bias is stored in CSV at calibration/player_bias.csv with columns:
  PLAYER_NAME, bias, n

update_bias(...) can be called after real outcomes are known.
"""

import os
import pandas as pd
import logging

CALIBRATION_DIR = "calibration"
BIAS_FILE = os.path.join(CALIBRATION_DIR, "player_bias.csv")

logger = logging.getLogger(__name__)


def ensure_dir(d: str):
    if not os.path.exists(d):
        os.makedirs(d, exist_ok=True)


def load_bias() -> pd.DataFrame:
    if os.path.exists(BIAS_FILE):
        try:
            df = pd.read_csv(BIAS_FILE)
            if 'PLAYER_NAME' in df.columns and 'bias' in df.columns:
                return df
        except Exception:
            pass
    return pd.DataFrame(columns=['PLAYER_NAME', 'bias', 'n'])


def apply_bias(pred_df: pd.DataFrame, cap: float = 5.0) -> pd.DataFrame:
    """Merge player-level bias and add Calibrated_Predicted_Points column."""
    bias_df = load_bias()
    if bias_df.empty:
        pred_df['Calibrated_Predicted_Points'] = pred_df['Predicted_Points']
        return pred_df
    merged = pred_df.merge(bias_df, how='left', left_on='Player_Name', right_on='PLAYER_NAME')
    merged['bias'] = merged['bias'].fillna(0.0)
    # Cap the bias to avoid runaway corrections
    merged['bias'] = merged['bias'].clip(lower=-cap, upper=cap)
    merged['Calibrated_Predicted_Points'] = merged['Predicted_Points'] + merged['bias']
    merged.drop(columns=['PLAYER_NAME'], inplace=True, errors='ignore')
    return merged


def update_bias(results_with_actuals: pd.DataFrame, decay: float = 0.9):
    """
    Update per-player bias using recent residuals.
    results_with_actuals must include: Player_Name, Predicted_Points, ACTUAL_PTS
    bias' := decay * bias + (1-decay) * residual
    """
    ensure_dir(CALIBRATION_DIR)
    bias_df = load_bias()

    bias_map = {r.PLAYER_NAME: (r.bias, r.n) for r in bias_df.itertuples(index=False)}
    updates = {}

    for r in results_with_actuals.itertuples(index=False):
        name = getattr(r, 'Player_Name', None)
        pred = float(getattr(r, 'Predicted_Points', 0.0))
        actual = float(getattr(r, 'ACTUAL_PTS', pred))
        residual = actual - pred
        old_bias, old_n = bias_map.get(name, (0.0, 0))
        new_bias = decay * old_bias + (1 - decay) * residual
        updates[name] = (new_bias, old_n + 1)

    out_rows = []
    # Keep all old rows, apply updates
    seen = set()
    for name, (old_bias, old_n) in bias_map.items():
        if name in updates:
            b, n = updates[name]
            out_rows.append({'PLAYER_NAME': name, 'bias': b, 'n': n})
            seen.add(name)
        else:
            out_rows.append({'PLAYER_NAME': name, 'bias': old_bias, 'n': old_n})

    for name, (b, n) in updates.items():
        if name not in seen:
            out_rows.append({'PLAYER_NAME': name, 'bias': b, 'n': n})

    pd.DataFrame(out_rows).to_csv(BIAS_FILE, index=False)
    logger.info(f"Calibration bias updated for {len(updates)} players")


