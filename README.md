NBA Points Prediction Model

Overview
This project predicts NBA player points using multi-season data, advanced feature engineering (rolling stats, usage, ON/OFF), and multiple ML models (XGBoost best). Daily pipeline fetches schedule, injuries, and produces per-game predictions with confidence bands.

Setup
1) Python 3.9 recommended
2) pip install -r requirements.txt

Data Workflow
- Collect: python3 main.py collect
- Process: python3 main.py process
- Train:   python3 main.py train
- Evaluate: python3 main.py evaluate
- Retune (walk-forward CV): python3 main.py retune
- Predict today: python3 main.py predict [--date YYYY-MM-DD]
- Lineup snapshot: python3 main.py lineup [--date YYYY-MM-DD]

Live Data
- Schedule: ESPN JSON → NBA live scoreboard → NBA season JSON
- Injuries: ESPN injuries page → NBA PDF → NBA CDN → Rotowire
- Rosters: NBA commonteamroster API with ESPN depth chart fallback

Features (highlights)
- Rolling stats with no leakage (shifted)
- Usage rate, TS%, PER, PTS/MIN, FGA/MIN (lagged)
- Opponent defensive aggregates
- Star-absence ON/OFF features and usage-based adjustments
- Minutes priors via MIN_rolling_10 (configurable)

Daily Predictions
- Filters OUT/inactive players
- Adjusts predictions for teammates OUT
- Groups by real games using team tricodes/rosters
- Saves to predictions/predictions_*.csv

# NBA Player Points Prediction Model

An advanced machine learning model for predicting NBA player point totals using comprehensive feature engineering and multiple model architectures.

## Features

- **Historical Data**: Trained on 5+ seasons of NBA data
- **Advanced Feature Engineering**:
  - Rolling statistics (5, 10, 15, 20 game windows)
  - Advanced metrics (Usage Rate, True Shooting %, PER)
  - Opponent defensive ratings by position
  - Rest days, home/away, back-to-back indicators
  - Injury and availability data
  
- **Multiple Models**: XGBoost, LightGBM, CatBoost, Neural Networks, and Ensemble methods
- **Hyperparameter Optimization**: Automated tuning with Optuna
- **Daily Predictions**: Generate predictions for upcoming games

## Setup

```bash
# Install dependencies
pip install -r requirements.txt
```

## Usage

### Collect Data
```bash
python main.py collect --seasons 5
```

### Train Model
```bash
python main.py train
```

### Evaluate Model
```bash
python main.py evaluate
```

### Generate Daily Predictions
```bash
python main.py predict
```

## Project Structure

```
/MODEL
├── requirements.txt
├── README.md
├── config.py
├── main.py
├── data_collection.py
├── feature_engineering.py
├── models.py
├── optimization.py
├── evaluation.py
├── predict.py
├── utils.py
├── data/
│   ├── raw/
│   └── processed/
├── models/
└── predictions/
```

## Model Performance Targets

- MAE < 4 points on test set
- Comprehensive feature importance analysis
- Performance breakdown by player tier


