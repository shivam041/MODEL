"""
Model implementations for NBA points prediction
"""

import pandas as pd
import numpy as np
import logging
import joblib
import os

from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import lightgbm as lgb
import catboost as cb

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    TENSORFLOW_AVAILABLE = True
except ImportError as e:
    TENSORFLOW_AVAILABLE = False
    # Suppress logging until logger is set up
    pass

import config
from utils import ensure_dir, setup_logging

logger = setup_logging()

class ModelBase:
    """Base class for all models"""
    
    def __init__(self, name):
        self.name = name
        self.model = None
        
    def train(self, X_train, y_train, X_val=None, y_val=None):
        raise NotImplementedError
    
    def predict(self, X):
        return self.model.predict(X)
    
    def save(self, filepath):
        ensure_dir(os.path.dirname(filepath))
        joblib.dump(self.model, filepath)
        logger.info(f"Model saved to {filepath}")
    
    def load(self, filepath):
        self.model = joblib.load(filepath)
        logger.info(f"Model loaded from {filepath}")

class RFModel(ModelBase):
    """Random Forest Regressor"""
    
    def __init__(self, n_estimators=200, max_depth=20, random_state=config.RANDOM_SEED):
        super().__init__("RandomForest")
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            min_samples_leaf=config.MIN_SAMPLES_LEAF,
            n_jobs=-1
        )
    
    def train(self, X_train, y_train, X_val=None, y_val=None):
        logger.info(f"Training {self.name}...")
        self.model.fit(X_train, y_train)
        
        if X_val is not None and y_val is not None and len(X_val) > 0:
            val_pred = self.model.predict(X_val)
            val_mae = mean_absolute_error(y_val, val_pred)
            logger.info(f"{self.name} Validation MAE: {val_mae:.3f}")
        
        return self

class XGBModel(ModelBase):
    """XGBoost Regressor"""
    
    def __init__(self, n_estimators=200, max_depth=8, learning_rate=0.1, random_state=config.RANDOM_SEED):
        super().__init__("XGBoost")
        self.model = xgb.XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=random_state,
            min_child_weight=5,
            n_jobs=-1,
            tree_method='hist'
        )
    
    def train(self, X_train, y_train, X_val=None, y_val=None):
        logger.info(f"Training {self.name}...")
        
        eval_set = [(X_train, y_train)]
        if X_val is not None and y_val is not None and len(X_val) > 0:
            eval_set.append((X_val, y_val))
        
        self.model.fit(
            X_train, y_train,
            eval_set=eval_set,
            verbose=False
        )
        
        if X_val is not None and y_val is not None and len(X_val) > 0:
            val_pred = self.model.predict(X_val)
            val_mae = mean_absolute_error(y_val, val_pred)
            logger.info(f"{self.name} Validation MAE: {val_mae:.3f}")
        
        return self

class LightGBMModel(ModelBase):
    """LightGBM Regressor"""
    
    def __init__(self, n_estimators=200, max_depth=8, learning_rate=0.1, random_state=config.RANDOM_SEED):
        super().__init__("LightGBM")
        self.model = lgb.LGBMRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=random_state,
            min_child_samples=5,
            n_jobs=-1
        )
    
    def train(self, X_train, y_train, X_val=None, y_val=None):
        logger.info(f"Training {self.name}...")
        
        eval_set = [(X_train, y_train)]
        if X_val is not None and y_val is not None and len(X_val) > 0:
            eval_set.append((X_val, y_val))
        
        self.model.fit(
            X_train, y_train,
            eval_set=eval_set,
            callbacks=[lgb.log_evaluation(period=0)]
        )
        
        if X_val is not None and y_val is not None and len(X_val) > 0:
            val_pred = self.model.predict(X_val)
            val_mae = mean_absolute_error(y_val, val_pred)
            logger.info(f"{self.name} Validation MAE: {val_mae:.3f}")
        
        return self

class CatBoostModel(ModelBase):
    """CatBoost Regressor"""
    
    def __init__(self, iterations=200, max_depth=8, learning_rate=0.1, random_seed=config.RANDOM_SEED):
        super().__init__("CatBoost")
        self.model = cb.CatBoostRegressor(
            iterations=iterations,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_seed=random_seed,
            verbose=False,
            thread_count=-1
        )
    
    def train(self, X_train, y_train, X_val=None, y_val=None):
        logger.info(f"Training {self.name}...")
        
        eval_set = [(X_train, y_train)]
        if X_val is not None and y_val is not None and len(X_val) > 0:
            eval_set.append((X_val, y_val))
        
        self.model.fit(
            X_train, y_train,
            eval_set=eval_set,
            verbose=False
        )
        
        if X_val is not None and y_val is not None and len(X_val) > 0:
            val_pred = self.model.predict(X_val)
            val_mae = mean_absolute_error(y_val, val_pred)
            logger.info(f"{self.name} Validation MAE: {val_mae:.3f}")
        
        return self

class NeuralNetworkModel(ModelBase):
    """Neural Network using TensorFlow/Keras"""
    
    def __init__(self, input_dim, hidden_layers=[256, 128, 64], dropout_rate=0.3):
        super().__init__("NeuralNetwork")
        
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow not available")
        
        self.input_dim = input_dim
        self.scaler = StandardScaler()
        
        # Build model
        model = keras.Sequential()
        
        # Input layer
        model.add(layers.Dense(hidden_layers[0], activation='relu', input_shape=(input_dim,)))
        model.add(layers.Dropout(dropout_rate))
        
        # Hidden layers
        for units in hidden_layers[1:]:
            model.add(layers.Dense(units, activation='relu'))
            model.add(layers.Dropout(dropout_rate))
        
        # Output layer
        model.add(layers.Dense(1, activation='linear'))
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='mean_absolute_error',
            metrics=['mae']
        )
        
        self.model = model
    
    def train(self, X_train, y_train, X_val=None, y_val=None):
        logger.info(f"Training {self.name}...")
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        # Prepare validation set
        validation_data = None
        if X_val is not None and y_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
            validation_data = (X_val_scaled, y_val)
        
        # Train model
        history = self.model.fit(
            X_train_scaled, y_train,
            validation_data=validation_data,
            epochs=100,
            batch_size=64,
            verbose=0,
            callbacks=[
                keras.callbacks.EarlyStopping(
                    monitor='val_loss',
                    patience=10,
                    restore_best_weights=True
                )
            ]
        )
        
        if X_val is not None and y_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
            val_pred = self.model.predict(X_val_scaled)
            val_mae = mean_absolute_error(y_val, val_pred)
            logger.info(f"{self.name} Validation MAE: {val_mae:.3f}")
        
        return self
    
    def predict(self, X):
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled, verbose=0).flatten()

class EnsembleModel(ModelBase):
    """Ensemble of multiple models"""
    
    def __init__(self, models):
        super().__init__("Ensemble")
        self.models = models
    
    def train(self, X_train, y_train, X_val=None, y_val=None):
        logger.info(f"Training {self.name} with {len(self.models)} models...")
        
        for model in self.models:
            model.train(X_train, y_train, X_val, y_val)
        
        return self
    
    def predict(self, X):
        predictions = [model.predict(X) for model in self.models]
        # Simple average ensemble
        return np.mean(predictions, axis=0)


class MinutesModel(ModelBase):
    """Predict minutes (Stage A)."""
    def __init__(self, n_estimators=300, max_depth=8, learning_rate=0.1, random_state=config.RANDOM_SEED):
        super().__init__("MinutesModel")
        self.model = xgb.XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=random_state,
            min_child_weight=3,
            subsample=0.9,
            colsample_bytree=0.8,
            tree_method='hist'
        )

    def train(self, X_train, y_train, X_val=None, y_val=None):
        logger.info(f"Training {self.name}...")
        eval_set = [(X_train, y_train)]
        if X_val is not None and y_val is not None and len(X_val) > 0:
            eval_set.append((X_val, y_val))
        self.model.fit(X_train, y_train, eval_set=eval_set, verbose=False)
        return self


class RateModel(ModelBase):
    """Predict points per minute (Stage B)."""
    def __init__(self, n_estimators=400, max_depth=8, learning_rate=0.08, random_state=config.RANDOM_SEED):
        super().__init__("RateModel")
        # Use quantile regression for median (p50) to reduce optimistic tails
        self.model = lgb.LGBMRegressor(
            objective='quantile',
            alpha=0.5,
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=random_state,
            min_child_samples=10,
            subsample=0.9,
            colsample_bytree=0.9
        )

    def train(self, X_train, y_train, X_val=None, y_val=None):
        logger.info(f"Training {self.name}...")
        eval_set = [(X_train, y_train)]
        if X_val is not None and y_val is not None:
            eval_set.append((X_val, y_val))
        self.model.fit(X_train, y_train, eval_set=eval_set, callbacks=[lgb.log_evaluation(period=0)])
        return self

class AttemptsModel(ModelBase):
    """Predict FGA_PER_MIN_LAG, FG3A_PER_MIN_LAG, FTA_PER_MIN_LAG."""
    target_names = ["FGA_PER_MIN_LAG", "FG3A_PER_MIN_LAG", "FTA_PER_MIN_LAG"]
    def __init__(self, n_estimators=200, max_depth=6, learning_rate=0.12, random_state=config.RANDOM_SEED):
        super().__init__("AttemptsModel")
        # Monotonicity: +w.r.t. USAGE_RATE_ZN, FGA_PER_MIN_LAG
        monotone = []
        self.feature_names = None
        self.target_names_ = self.target_names
        self.monotone_map = {"USAGE_RATE_ZN": 1, "FGA_PER_MIN_LAG": 1}
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.models = {}
    def _get_monotone(self, feature_cols):
        return [self.monotone_map.get(fn, 0) for fn in feature_cols]
    def train(self, X, y_dict, X_val=None, y_val_dict=None):
        self.feature_names = list(X.columns)
        for t in self.target_names_:
            y = y_dict[t]
            y_val = y_val_dict[t] if y_val_dict and t in y_val_dict else None
            model = lgb.LGBMRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                random_state=self.random_state,
                monotone_constraints=self._get_monotone(self.feature_names),
                min_child_samples=8,
                subsample=0.9,
                colsample_bytree=0.9,
            )
            eval_set = [(X, y)]
            if X_val is not None and y_val is not None:
                eval_set.append((X_val, y_val))
            model.fit(X, y, eval_set=eval_set, callbacks=[lgb.log_evaluation(period=0)])
            self.models[t] = model
        return self
    def predict(self, X):
        return {t: self.models[t].predict(X) for t in self.target_names_}
    def save(self, filepath_prefix):
        for t in self.target_names_:
            joblib.dump(self.models[t], f"{filepath_prefix}_{t}.joblib")
    def load(self, filepath_prefix):
        for t in self.target_names_:
            self.models[t] = joblib.load(f"{filepath_prefix}_{t}.joblib")

class EffModel(ModelBase):
    """Predict FG_PCT_LAG, FG3_PCT_LAG, FT_PCT_LAG (prior-game shooting% eff)."""
    target_names = ["FG_PCT_LAG", "FG3_PCT_LAG", "FT_PCT_LAG"]
    def __init__(self, n_estimators=200, max_depth=5, learning_rate=0.09, random_state=config.RANDOM_SEED):
        super().__init__("EffModel")
        # Monotonicity: +w.r.t. usage/shot rate/percentile
        self.monotone_map = {"USAGE_RATE_ZN": 1, "FGA_PER_MIN_LAG": 1}
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.feature_names = None
        self.models = {}
        self.target_names_ = self.target_names
    def _get_monotone(self, feature_cols):
        return [self.monotone_map.get(fn, 0) for fn in feature_cols]
    def train(self, X, y_dict, X_val=None, y_val_dict=None):
        self.feature_names = list(X.columns)
        for t in self.target_names_:
            y = y_dict[t]
            y_val = y_val_dict[t] if y_val_dict and t in y_val_dict else None
            model = lgb.LGBMRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                random_state=self.random_state,
                monotone_constraints=self._get_monotone(self.feature_names),
                min_child_samples=8,
                subsample=0.9,
                colsample_bytree=0.9,
            )
            eval_set = [(X, y)]
            if X_val is not None and y_val is not None:
                eval_set.append((X_val, y_val))
            model.fit(X, y, eval_set=eval_set, callbacks=[lgb.log_evaluation(period=0)])
            self.models[t] = model
        return self
    def predict(self, X):
        return {t: self.models[t].predict(X) for t in self.target_names_}
    def save(self, filepath_prefix):
        for t in self.target_names_:
            joblib.dump(self.models[t], f"{filepath_prefix}_{t}.joblib")
    def load(self, filepath_prefix):
        for t in self.target_names_:
            self.models[t] = joblib.load(f"{filepath_prefix}_{t}.joblib")

class LSTMEmbeddingModel(ModelBase):
    """
    LSTM model for extracting temporal embeddings from player sequences.
    
    Architecture:
    - Input: Sequences of shape (T, 6) where T=10, features=[FGA_PER_MIN, FG3A_PER_MIN, FTA_PER_MIN, FG_PCT, FG3_PCT, FT_PCT]
    - Shared LSTM layer: Extracts temporal patterns
    - Two embedding heads: Attempts (16-dim) and Efficiency (16-dim)
    - Training targets: Next-game values of the 6 features
    """
    
    def __init__(self, sequence_length=None, lstm_units=None, embedding_dim=None, 
                 dropout=None, learning_rate=None):
        super().__init__("LSTMEmbeddingModel")
        
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow not available")
        
        # Use config defaults
        self.sequence_length = sequence_length or config.LSTM_SEQUENCE_LENGTH
        self.lstm_units = lstm_units or config.LSTM_UNITS
        self.embedding_dim = embedding_dim or config.LSTM_EMBEDDING_DIM
        self.dropout = dropout if dropout is not None else config.LSTM_DROPOUT
        self.learning_rate = learning_rate or config.LSTM_LEARNING_RATE
        
        self.model = None
        self.embedding_model = None  # Model for extracting embeddings only
        
    def _build_model(self):
        """Build the Keras model with shared LSTM and two embedding heads."""
        # Input layer: (batch_size, sequence_length, 6)
        input_layer = keras.Input(shape=(self.sequence_length, 6), name='sequence_input')
        
        # LSTM layer
        lstm_out = layers.LSTM(
            self.lstm_units,
            return_sequences=False,
            dropout=self.dropout,
            name='lstm_layer'
        )(input_layer)
        
        # Shared dense layer for intermediate representation
        shared_dense = layers.Dense(32, activation='relu', name='shared_dense')(lstm_out)
        shared_dense = layers.Dropout(self.dropout)(shared_dense)
        
        # Two embedding heads
        attempts_emb = layers.Dense(self.embedding_dim, activation='linear', name='embeddings_attempts')(shared_dense)
        efficiency_emb = layers.Dense(self.embedding_dim, activation='linear', name='embeddings_efficiency')(shared_dense)
        
        # Output heads for training (predict next-game values)
        attempts_output = layers.Dense(3, activation='linear', name='attempts_output')(attempts_emb)
        efficiency_output = layers.Dense(3, activation='linear', name='efficiency_output')(efficiency_emb)
        
        # Create model
        model = keras.Model(
            inputs=input_layer,
            outputs={
                'attempts_output': attempts_output,
                'efficiency_output': efficiency_output,
                'embeddings_attempts': attempts_emb,
                'embeddings_efficiency': efficiency_emb
            },
            name='lstm_embedding_model'
        )
        
        # Compile with separate losses for each output head
        # Only training outputs are included in loss dict
        # Use legacy optimizer for compatibility
        try:
            optimizer = keras.optimizers.legacy.Adam(learning_rate=self.learning_rate)
        except AttributeError:
            # Fallback to regular Adam if legacy not available
            optimizer = keras.optimizers.Adam(learning_rate=self.learning_rate)
        
        model.compile(
            optimizer=optimizer,
            loss={
                'attempts_output': 'mse',
                'efficiency_output': 'mse'
            },
            loss_weights={
                'attempts_output': 1.0,
                'efficiency_output': 1.0
            },
            metrics=['mae']
        )
        
        return model
    
    def train(self, X_sequences, y_attempts_dict, y_efficiency_dict, 
              X_val=None, y_attempts_val=None, y_efficiency_val=None,
              batch_size=None, epochs=None, verbose=0):
        """
        Train the LSTM model.
        
        Args:
            X_sequences: numpy array of shape (N, T, 6) - sequence data
            y_attempts_dict: dict with keys ['FGA_PER_MIN_LAG', 'FG3A_PER_MIN_LAG', 'FTA_PER_MIN_LAG']
            y_efficiency_dict: dict with keys ['FG_PCT_LAG', 'FG3_PCT_LAG', 'FT_PCT_LAG']
            X_val: validation sequences (optional)
            y_attempts_val: validation attempts targets (optional)
            y_efficiency_val: validation efficiency targets (optional)
            batch_size: batch size (default from config)
            epochs: number of epochs (default from config)
            verbose: verbosity level
        """
        logger.info("Building LSTM embedding model...")
        self.model = self._build_model()
        
        batch_size = batch_size or config.LSTM_BATCH_SIZE
        epochs = epochs or config.LSTM_EPOCHS
        
        # Prepare training targets - handle NaN/Inf values
        attempts_arr = np.column_stack([
            y_attempts_dict['FGA_PER_MIN_LAG'],
            y_attempts_dict['FG3A_PER_MIN_LAG'],
            y_attempts_dict['FTA_PER_MIN_LAG']
        ])
        efficiency_arr = np.column_stack([
            y_efficiency_dict['FG_PCT_LAG'],
            y_efficiency_dict['FG3_PCT_LAG'],
            y_efficiency_dict['FT_PCT_LAG']
        ])
        
        # Replace NaN/Inf with 0 (or median)
        attempts_arr = np.nan_to_num(attempts_arr, nan=0.0, posinf=0.0, neginf=0.0)
        efficiency_arr = np.nan_to_num(efficiency_arr, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Clip extreme values to prevent training instability
        attempts_arr = np.clip(attempts_arr, -10.0, 10.0)
        efficiency_arr = np.clip(efficiency_arr, 0.0, 1.0)  # Percentages should be 0-1
        
        y_train = {
            'attempts_output': attempts_arr,
            'efficiency_output': efficiency_arr
        }
        
        # Prepare validation data - handle NaN/Inf values
        validation_data = None
        if X_val is not None and y_attempts_val is not None and y_efficiency_val is not None:
            val_attempts_arr = np.column_stack([
                y_attempts_val['FGA_PER_MIN_LAG'],
                y_attempts_val['FG3A_PER_MIN_LAG'],
                y_attempts_val['FTA_PER_MIN_LAG']
            ])
            val_efficiency_arr = np.column_stack([
                y_efficiency_val['FG_PCT_LAG'],
                y_efficiency_val['FG3_PCT_LAG'],
                y_efficiency_val['FT_PCT_LAG']
            ])
            
            # Replace NaN/Inf with 0
            val_attempts_arr = np.nan_to_num(val_attempts_arr, nan=0.0, posinf=0.0, neginf=0.0)
            val_efficiency_arr = np.nan_to_num(val_efficiency_arr, nan=0.0, posinf=0.0, neginf=0.0)
            
            # Clip extreme values
            val_attempts_arr = np.clip(val_attempts_arr, -10.0, 10.0)
            val_efficiency_arr = np.clip(val_efficiency_arr, 0.0, 1.0)
            
            y_val = {
                'attempts_output': val_attempts_arr,
                'efficiency_output': val_efficiency_arr
            }
            validation_data = (X_val, y_val)
        
        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss' if validation_data else 'loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss' if validation_data else 'loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6,
                verbose=1
            )
        ]
        
        # Check for NaN/Inf in sequences
        if np.any(np.isnan(X_sequences)) or np.any(np.isinf(X_sequences)):
            logger.warning("Found NaN/Inf in sequences. Replacing with 0.")
            X_sequences = np.nan_to_num(X_sequences, nan=0.0, posinf=0.0, neginf=0.0)
        
        if validation_data is not None:
            X_val_clean = validation_data[0]
            if np.any(np.isnan(X_val_clean)) or np.any(np.isinf(X_val_clean)):
                logger.warning("Found NaN/Inf in validation sequences. Replacing with 0.")
                X_val_clean = np.nan_to_num(X_val_clean, nan=0.0, posinf=0.0, neginf=0.0)
                validation_data = (X_val_clean, validation_data[1])
        
        logger.info(f"Training LSTM model: {len(X_sequences)} samples, batch_size={batch_size}, epochs={epochs}")
        logger.info(f"Target stats - Attempts: min={attempts_arr.min():.4f}, max={attempts_arr.max():.4f}, mean={attempts_arr.mean():.4f}")
        logger.info(f"Target stats - Efficiency: min={efficiency_arr.min():.4f}, max={efficiency_arr.max():.4f}, mean={efficiency_arr.mean():.4f}")
        
        # Train
        history = self.model.fit(
            X_sequences,
            y_train,
            validation_data=validation_data,
            batch_size=batch_size,
            epochs=epochs,
            callbacks=callbacks,
            verbose=verbose
        )
        
        # Create embedding-only model for inference
        self.embedding_model = keras.Model(
            inputs=self.model.input,
            outputs={
                'embeddings_attempts': self.model.get_layer('embeddings_attempts').output,
                'embeddings_efficiency': self.model.get_layer('embeddings_efficiency').output
            }
        )
        
        logger.info("LSTM model training complete")
        return self
    
    def extract_embeddings(self, X_sequences):
        """
        Extract embeddings from sequences.
        
        Args:
            X_sequences: numpy array of shape (N, T, 6)
        
        Returns:
            dict with keys:
            - 'attempts_emb': numpy array of shape (N, 16)
            - 'efficiency_emb': numpy array of shape (N, 16)
        """
        if self.embedding_model is None:
            # Create embedding model if not already created
            if self.model is None:
                raise ValueError("Model not trained. Call train() first.")
            self.embedding_model = keras.Model(
                inputs=self.model.input,
                outputs={
                    'embeddings_attempts': self.model.get_layer('embeddings_attempts').output,
                    'embeddings_efficiency': self.model.get_layer('embeddings_efficiency').output
                }
            )
        
        # Handle empty sequences
        if len(X_sequences) == 0:
            logger.warning("Empty sequences provided. Returning zero embeddings.")
            embedding_dim = self.embedding_dim
            return {
                'attempts_emb': np.zeros((0, embedding_dim), dtype=np.float32),
                'efficiency_emb': np.zeros((0, embedding_dim), dtype=np.float32)
            }
        
        embeddings = self.embedding_model.predict(X_sequences, verbose=0)
        return {
            'attempts_emb': embeddings['embeddings_attempts'],
            'efficiency_emb': embeddings['embeddings_efficiency']
        }
    
    def save(self, filepath):
        """Save the model to file."""
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        ensure_dir(os.path.dirname(filepath))
        self.model.save(filepath)
        logger.info(f"LSTM model saved to {filepath}")
    
    def load(self, filepath):
        """Load the model from file."""
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow not available")
        
        try:
            # Try loading with compile=False to avoid optimizer issues
            self.model = keras.models.load_model(filepath, compile=False)
            
            # Recompile with legacy optimizer for compatibility
            try:
                optimizer = keras.optimizers.legacy.Adam(learning_rate=self.learning_rate)
            except AttributeError:
                optimizer = keras.optimizers.Adam(learning_rate=self.learning_rate)
            
            self.model.compile(
                optimizer=optimizer,
                loss={
                    'attempts_output': 'mse',
                    'efficiency_output': 'mse'
                },
                loss_weights={
                    'attempts_output': 1.0,
                    'efficiency_output': 1.0
                },
                metrics=['mae']
            )
            
        except Exception as e:
            logger.warning(f"Failed to load model with compile=False: {e}. Trying with compile=True...")
            # Fallback: try loading normally
            self.model = keras.models.load_model(filepath)
        
        # Recreate embedding model
        self.embedding_model = keras.Model(
            inputs=self.model.input,
            outputs={
                'embeddings_attempts': self.model.get_layer('embeddings_attempts').output,
                'embeddings_efficiency': self.model.get_layer('embeddings_efficiency').output
            }
        )
        logger.info(f"LSTM model loaded from {filepath}")

def evaluate_model(model, X, y_true):
    """
    Evaluate model and return metrics
    """
    predictions = model.predict(X)
    
    mae = mean_absolute_error(y_true, predictions)
    rmse = np.sqrt(mean_squared_error(y_true, predictions))
    r2 = r2_score(y_true, predictions)
    
    return {
        'mae': mae,
        'rmse': rmse,
        'r2': r2,
        'predictions': predictions
    }

