"""
Hybrid spam classifier using LightGBM.
Trained on fused BERT embeddings + structural features.
"""

import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import lightgbm as lgb
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, roc_auc_score
)

from src.config import get_config, MODELS_DIR


class HybridSpamClassifier:
    """
    LightGBM classifier for spam detection.
    
    Features:
    - Early stopping on validation AUC
    - Class imbalance handling
    - Feature importance extraction
    - Model serialization
    """
    
    def __init__(self, params: Optional[Dict] = None):
        """
        Initialize the classifier.
        
        Args:
            params: LightGBM parameters (uses config defaults if None)
        """
        config = get_config()
        lgb_config = config.lightgbm
        
        # Default parameters from config
        self.params = {
            'objective': lgb_config.get('objective', 'binary'),
            'metric': lgb_config.get('metric', ['binary_logloss', 'auc']),
            'num_leaves': lgb_config.get('num_leaves', 31),
            'learning_rate': lgb_config.get('learning_rate', 0.05),
            'is_unbalance': lgb_config.get('is_unbalance', True),
            'verbose': lgb_config.get('verbose', -1),
            'seed': config.data.get('random_seed', 42),
        }
        
        # Override with custom params
        if params:
            self.params.update(params)
        
        self.n_estimators = lgb_config.get('n_estimators', 1000)
        self.early_stopping_rounds = lgb_config.get('early_stopping_rounds', 20)
        
        self.model: Optional[lgb.Booster] = None
        self.feature_names: Optional[List[str]] = None
        self.best_iteration: Optional[int] = None
    
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        feature_names: Optional[List[str]] = None
    ) -> Dict[str, float]:
        """
        Train the classifier with early stopping.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            feature_names: Optional feature names for importance
            
        Returns:
            Dictionary of training metrics
        """
        print(f"Training LightGBM classifier...")
        print(f"  Training samples: {len(X_train)}")
        print(f"  Validation samples: {len(X_val)}")
        print(f"  Features: {X_train.shape[1]}")
        
        self.feature_names = feature_names
        
        # Create LightGBM datasets
        train_data = lgb.Dataset(
            X_train, 
            label=y_train,
            feature_name=feature_names
        )
        val_data = lgb.Dataset(
            X_val, 
            label=y_val,
            reference=train_data,
            feature_name=feature_names
        )
        
        # Train with early stopping
        callbacks = [
            lgb.early_stopping(self.early_stopping_rounds, verbose=True),
            lgb.log_evaluation(period=50)
        ]
        
        self.model = lgb.train(
            self.params,
            train_data,
            num_boost_round=self.n_estimators,
            valid_sets=[train_data, val_data],
            valid_names=['train', 'valid'],
            callbacks=callbacks
        )
        
        self.best_iteration = self.model.best_iteration
        print(f"Best iteration: {self.best_iteration}")
        
        # Compute metrics
        train_metrics = self.evaluate(X_train, y_train, prefix='train')
        val_metrics = self.evaluate(X_val, y_val, prefix='val')
        
        return {**train_metrics, **val_metrics}
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels.
        
        Args:
            X: Feature matrix
            
        Returns:
            Array of predicted labels (0 or 1)
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        proba = self.predict_proba(X)
        return (proba >= 0.5).astype(int)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict spam probability.
        
        Args:
            X: Feature matrix
            
        Returns:
            Array of spam probabilities
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        return self.model.predict(X, num_iteration=self.best_iteration)
    
    def evaluate(
        self, 
        X: np.ndarray, 
        y: np.ndarray,
        prefix: str = ''
    ) -> Dict[str, float]:
        """
        Evaluate the model on given data.
        
        Args:
            X: Feature matrix
            y: True labels
            prefix: Prefix for metric names
            
        Returns:
            Dictionary of metrics
        """
        y_pred = self.predict(X)
        y_proba = self.predict_proba(X)
        
        metrics = {
            'accuracy': accuracy_score(y, y_pred),
            'precision': precision_score(y, y_pred),
            'recall': recall_score(y, y_pred),
            'f1': f1_score(y, y_pred),
            'roc_auc': roc_auc_score(y, y_proba),
        }
        
        if prefix:
            metrics = {f"{prefix}_{k}": v for k, v in metrics.items()}
        
        return metrics
    
    def get_feature_importance(
        self, 
        importance_type: str = 'gain'
    ) -> Dict[str, float]:
        """
        Get feature importance scores.
        
        Args:
            importance_type: 'gain' or 'split'
            
        Returns:
            Dictionary of feature name -> importance
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        importance = self.model.feature_importance(importance_type=importance_type)
        
        if self.feature_names:
            return dict(zip(self.feature_names, importance))
        else:
            return {f"feature_{i}": imp for i, imp in enumerate(importance)}
    
    def save(self, path: Optional[Union[str, Path]] = None) -> str:
        """
        Save the model to disk.
        
        Args:
            path: Save path (uses default if None)
            
        Returns:
            Path where model was saved
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        if path is None:
            path = MODELS_DIR / "hybrid_classifier.txt"
        else:
            path = Path(path)
        
        path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save LightGBM model as text
        self.model.save_model(str(path))
        
        # Save metadata separately
        metadata = {
            'params': self.params,
            'feature_names': self.feature_names,
            'best_iteration': self.best_iteration,
            'n_estimators': self.n_estimators,
            'early_stopping_rounds': self.early_stopping_rounds,
        }
        metadata_path = path.with_suffix('.meta.pkl')
        with open(metadata_path, 'wb') as f:
            pickle.dump(metadata, f)
        
        print(f"Model saved to: {path}")
        return str(path)
    
    def load(self, path: Optional[Union[str, Path]] = None) -> 'HybridSpamClassifier':
        """
        Load the model from disk.
        
        Args:
            path: Model path (uses default if None)
            
        Returns:
            Self for chaining
        """
        if path is None:
            path = MODELS_DIR / "hybrid_classifier.txt"
        else:
            path = Path(path)
        
        self.model = lgb.Booster(model_file=str(path))
        
        # Load metadata
        metadata_path = path.with_suffix('.meta.pkl')
        if metadata_path.exists():
            with open(metadata_path, 'rb') as f:
                metadata = pickle.load(f)
            self.params = metadata.get('params', self.params)
            self.feature_names = metadata.get('feature_names')
            self.best_iteration = metadata.get('best_iteration')
            self.n_estimators = metadata.get('n_estimators', self.n_estimators)
            self.early_stopping_rounds = metadata.get('early_stopping_rounds', self.early_stopping_rounds)
        
        print(f"Model loaded from: {path}")
        return self
    
    def __repr__(self) -> str:
        status = "trained" if self.model else "untrained"
        return f"HybridSpamClassifier({status})"
