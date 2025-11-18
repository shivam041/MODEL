"""
Hyperparameter optimization using Optuna
"""

import optuna
import logging
from sklearn.metrics import mean_absolute_error

import config
from models import RFModel, XGBModel, LightGBMModel, CatBoostModel, NeuralNetworkModel
from utils import setup_logging
from evaluation import walk_forward_cv_evaluation
from feature_engineering import prepare_training_data
import pandas as pd

logger = setup_logging()

class OptunaOptimizer:
    """Optuna-based hyperparameter optimizer"""
    
    def __init__(self, model_type, X_train, y_train, X_val, y_val):
        self.model_type = model_type
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        self.best_params = None
        self.best_score = None
    
    def optimize(self, n_trials=None):
        """
        Optimize hyperparameters
        """
        if n_trials is None:
            n_trials = config.N_TRIALS_OPTUNA
        
        logger.info(f"Optimizing {self.model_type} with {n_trials} trials...")
        
        if self.model_type == "RandomForest":
            self.best_params, self.best_score = self._optimize_rf(n_trials)
        elif self.model_type == "XGBoost":
            self.best_params, self.best_score = self._optimize_xgb(n_trials)
        elif self.model_type == "LightGBM":
            self.best_params, self.best_score = self._optimize_lgbm(n_trials)
        elif self.model_type == "CatBoost":
            self.best_params, self.best_score = self._optimize_catboost(n_trials)
        elif self.model_type == "NeuralNetwork":
            self.best_params, self.best_score = self._optimize_nn(n_trials)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        logger.info(f"Best parameters: {self.best_params}")
        logger.info(f"Best MAE: {self.best_score:.3f}")
        
        return self.best_params, self.best_score
    
    def _optimize_rf(self, n_trials):
        """Optimize Random Forest"""
        def objective(trial):
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 100, 500),
                'max_depth': trial.suggest_int('max_depth', 10, 30),
                'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10)
            }
            
            model = RFModel(
                n_estimators=params['n_estimators'],
                max_depth=params['max_depth'],
                random_state=config.RANDOM_SEED
            )
            
            model.train(self.X_train, self.y_train, self.X_val, self.y_val)
            predictions = model.predict(self.X_val)
            mae = mean_absolute_error(self.y_val, predictions)
            
            return mae
        
        study = optuna.create_study(direction='minimize')
        study.optimize(objective, n_trials=n_trials)
        
        return study.best_params, study.best_value


def retune_xgb_with_walkforward(df: pd.DataFrame, n_trials: int = None):
    """
    Retune XGBoost using walk-forward CV as the objective.
    Returns best params and average CV MAE.
    """
    logger.info("Retuning XGBoost with walk-forward CV...")
    from models import XGBModel

    df_proc, feature_cols = prepare_training_data(df)

    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 200, 800),
            'max_depth': trial.suggest_int('max_depth', 4, 12),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.25),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 10)
        }
        model = XGBModel(
            n_estimators=params['n_estimators'],
            max_depth=params['max_depth'],
            learning_rate=params['learning_rate']
        )
        cv_df, avg = walk_forward_cv_evaluation(model, df.copy(), feature_cols, n_splits=5)
        # Use MAE as target
        return avg.get('MAE', 999.0) if avg else 999.0

    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=n_trials or 40)
    best = study.best_params
    best_score = study.best_value
    logger.info(f"Walk-forward best params: {best}  MAE: {best_score:.3f}")
    return best, best_score
    
    def _optimize_xgb(self, n_trials):
        """Optimize XGBoost using walk-forward CV objective with stronger regularization."""
        from evaluation import walk_forward_cv_evaluation
        from models import XGBModel
        import pandas as pd
        from feature_engineering import prepare_training_data

        # Build a single df from train+val for WF-CV
        df_train = self.X_train.copy()
        df_train['PTS'] = self.y_train
        df_val = self.X_val.copy()
        df_val['PTS'] = self.y_val
        df_combined = pd.concat([df_train, df_val], axis=0, ignore_index=True)

        def objective(trial):
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 200, 800),
                'max_depth': trial.suggest_int('max_depth', 4, 7),
                'learning_rate': trial.suggest_float('learning_rate', 0.03, 0.2),
                'min_child_weight': trial.suggest_int('min_child_weight', 6, 12),
                'gamma': trial.suggest_float('gamma', 1.0, 5.0),
                'subsample': trial.suggest_float('subsample', 0.6, 0.85),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 0.85),
            }
            model = XGBModel(
                n_estimators=params['n_estimators'],
                max_depth=params['max_depth'],
                learning_rate=params['learning_rate']
            )
            # Inject parameters
            model.model.set_params(
                min_child_weight=params['min_child_weight'],
                gamma=params['gamma'],
                subsample=params['subsample'],
                colsample_bytree=params['colsample_bytree']
            )
            cv_df, avg = walk_forward_cv_evaluation(model, df_combined.copy(), list(self.X_train.columns), n_splits=5)
            return avg.get('MAE', 999.0) if avg else 999.0

        study = optuna.create_study(direction='minimize')
        study.optimize(objective, n_trials=n_trials)
        return study.best_params, study.best_value
    
    def _optimize_lgbm(self, n_trials):
        """Optimize LightGBM using walk-forward CV objective."""
        from evaluation import walk_forward_cv_evaluation
        from models import LightGBMModel
        import pandas as pd

        df_train = self.X_train.copy(); df_train['PTS'] = self.y_train
        df_val = self.X_val.copy(); df_val['PTS'] = self.y_val
        df_combined = pd.concat([df_train, df_val], axis=0, ignore_index=True)

        def objective(trial):
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 200, 800),
                'max_depth': trial.suggest_int('max_depth', 4, 8),
                'learning_rate': trial.suggest_float('learning_rate', 0.03, 0.2),
                'min_child_samples': trial.suggest_int('min_child_samples', 10, 60),
                'subsample': trial.suggest_float('subsample', 0.6, 0.85),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 0.85),
                'reg_lambda': trial.suggest_float('reg_lambda', 1.0, 10.0),
                'reg_alpha': trial.suggest_float('reg_alpha', 0.0, 5.0)
            }
            model = LightGBMModel(
                n_estimators=params['n_estimators'],
                max_depth=params['max_depth'],
                learning_rate=params['learning_rate']
            )
            model.model.set_params(
                min_child_samples=params['min_child_samples'],
                subsample=params['subsample'],
                colsample_bytree=params['colsample_bytree'],
                reg_lambda=params['reg_lambda'],
                reg_alpha=params['reg_alpha']
            )
            cv_df, avg = walk_forward_cv_evaluation(model, df_combined.copy(), list(self.X_train.columns), n_splits=5)
            return avg.get('MAE', 999.0) if avg else 999.0

        study = optuna.create_study(direction='minimize')
        study.optimize(objective, n_trials=n_trials)
        return study.best_params, study.best_value
    
    def _optimize_catboost(self, n_trials):
        """Optimize CatBoost"""
        def objective(trial):
            params = {
                'iterations': trial.suggest_int('iterations', 100, 500),
                'max_depth': trial.suggest_int('max_depth', 4, 12),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3)
            }
            
            model = CatBoostModel(
                iterations=params['iterations'],
                max_depth=params['max_depth'],
                learning_rate=params['learning_rate'],
                random_seed=config.RANDOM_SEED
            )
            
            model.train(self.X_train, self.y_train, self.X_val, self.y_val)
            predictions = model.predict(self.X_val)
            mae = mean_absolute_error(self.y_val, predictions)
            
            return mae
        
        study = optuna.create_study(direction='minimize')
        study.optimize(objective, n_trials=n_trials)
        
        return study.best_params, study.best_value
    
    def _optimize_nn(self, n_trials):
        """Optimize Neural Network"""
        def objective(trial):
            params = {
                'hidden_layers': [trial.suggest_int('layer1', 64, 512),
                                trial.suggest_int('layer2', 32, 256),
                                trial.suggest_int('layer3', 16, 128)],
                'dropout_rate': trial.suggest_float('dropout_rate', 0.1, 0.5),
                'learning_rate': trial.suggest_float('learning_rate', 0.0001, 0.01)
            }
            
            try:
                model = NeuralNetworkModel(
                    input_dim=self.X_train.shape[1],
                    hidden_layers=params['hidden_layers'],
                    dropout_rate=params['dropout_rate']
                )
                model.model.compile(
                    optimizer=f'Adam(learning_rate={params["learning_rate"]})',
                    loss='mean_absolute_error',
                    metrics=['mae']
                )
                
                model.train(self.X_train, self.y_train, self.X_val, self.y_val)
                predictions = model.predict(self.X_val)
                mae = mean_absolute_error(self.y_val, predictions)
                
                return mae
            except Exception as e:
                logger.warning(f"Trial failed: {e}")
                return 1000.0  # High penalty for failed trials
        
        study = optuna.create_study(direction='minimize')
        study.optimize(objective, n_trials=n_trials)
        
        return study.best_params, study.best_value

