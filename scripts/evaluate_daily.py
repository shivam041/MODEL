import argparse
import os
import re
import pandas as pd
from datetime import datetime
from nba_api.stats.endpoints import boxscoretraditionalv2
from schedule import get_games_for_date

def normalize_name(s):
    s = (s or '').strip()
    s = re.sub(r'[.,]', '', s)
    s = re.sub(r'\s+', ' ', s)
    return s

def fetch_actuals(date_str):
    games = get_games_for_date(date_str)
    rows = []
    for g in games:
        gid = g.get('gameId')
        if not gid:
            continue
        try:
            bs = boxscoretraditionalv2.BoxScoreTraditionalV2(game_id=gid)
            df = bs.get_data_frames()[0]
            for r in df.itertuples(index=False):
                name = normalize_name(getattr(r, 'PLAYER_NAME', ''))
                pts = getattr(r, 'PTS', 0.0)
                team = getattr(r, 'TEAM_ABBREVIATION', '')
                rows.append({'Player_Name': name, 'Actual_PTS': pts, 'TEAM': team})
        except Exception:
            continue
    return pd.DataFrame(rows)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--date', required=True, help='YYYY-MM-DD (ET)')
    ap.add_argument('--pred', required=True, help='Predictions CSV path')
    args = ap.parse_args()

    preds = pd.read_csv(args.pred)
    preds['Player_Name'] = preds['Player_Name'].map(normalize_name)

    actuals = fetch_actuals(args.date)
    if actuals.empty:
        print('No actuals fetched'); return

    df = preds.merge(actuals, on='Player_Name', how='inner')
    if 'Calibrated_Predicted_Points' not in df.columns:
        df['Calibrated_Predicted_Points'] = df['Predicted_Points']

    df['Error'] = df['Calibrated_Predicted_Points'] - df['Actual_PTS']
    mae = (df['Error'].abs()).mean()
    rmse = (df['Error']**2).mean()**0.5
    within3 = (df['Error'].abs() <= 3).mean()*100
    over10_over = ((df['Calibrated_Predicted_Points'] - df['Actual_PTS'] - 10).clip(lower=0)).mean()

    print(f"Samples: {len(df)}  MAE: {mae:.2f}  RMSE: {rmse:.2f}  Within3: {within3:.1f}%  Over10Over: {over10_over:.2f}")
    print("\nTop 10 Overpredicts:")
    print(df.sort_values('Error', ascending=False).head(10)[['Player_Name','TEAM','Calibrated_Predicted_Points','Actual_PTS','Error']])
    print("\nTop 10 Underpredicts:")
    print(df.sort_values('Error', ascending=True).head(10)[['Player_Name','TEAM','Calibrated_Predicted_Points','Actual_PTS','Error']])

    by_team = df.groupby('TEAM')['Error'].mean().sort_values(ascending=False)
    print("\nMean Error by TEAM (positive = overpredict):")
    print(by_team.head(10))

if __name__ == '__main__':
    main()
