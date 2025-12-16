"""
Baseline spam classifier using TF-IDF + Naive Bayes.
Provides a traditional ML baseline for comparison.
"""

import pickle
from pathlib import Path
from typing import Dict, Optional, Union

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score
)

from src.config import get_config, MODELS_DIR


class BaselineSpamClassifier:
    """
    Traditional TF-IDF + Naive Bayes spam classifier.
    
    Used as a baseline to compare against the hybrid model.
    This represents the "classic" approach to text classification.
    """
    
    def __init__(
        self,
        max_features: Optional[int] = None,
        ngram_range: tuple = (1, 2)
    ):
        """
        Initialize the baseline classifier.
        
        Args:
            max_features: Maximum vocabulary size (default from config)
            ngram_range: Range of n-grams to use
        """
        config = get_config()
        baseline_config = config.baseline
        
        self.max_features = max_features or baseline_config.get('tfidf_max_features', 10000)
        self.ngram_range = ngram_range
        
        # Create pipeline
        self.pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(
                max_features=self.max_features,
                ngram_range=self.ngram_range,
                stop_words='english',
                lowercase=True,
                strip_accents='unicode',
            )),
            ('classifier', MultinomialNB())
        ])
        
        self.is_trained = False
    
    def train(
        self,
        X_train: list,
        y_train: np.ndarray,
        X_val: Optional[list] = None,
        y_val: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """
        Train the classifier.
        
        Args:
            X_train: List of training texts
            y_train: Training labels
            X_val: Optional validation texts
            y_val: Optional validation labels
            
        Returns:
            Dictionary of training/validation metrics
        """
        print(f"Training Baseline classifier (TF-IDF + Naive Bayes)...")
        print(f"  Training samples: {len(X_train)}")
        print(f"  Max features: {self.max_features}")
        print(f"  N-gram range: {self.ngram_range}")
        
        # Fit the pipeline
        self.pipeline.fit(X_train, y_train)
        self.is_trained = True
        
        # Get vocabulary size
        vocab_size = len(self.pipeline.named_steps['tfidf'].vocabulary_)
        print(f"  Vocabulary size: {vocab_size}")
        
        # Compute metrics
        metrics = self.evaluate(X_train, y_train, prefix='train')
        
        if X_val is not None and y_val is not None:
            print(f"  Validation samples: {len(X_val)}")
            val_metrics = self.evaluate(X_val, y_val, prefix='val')
            metrics.update(val_metrics)
        
        return metrics
    
    def predict(self, X: list) -> np.ndarray:
        """
        Predict class labels.
        
        Args:
            X: List of texts
            
        Returns:
            Array of predicted labels (0 or 1)
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        return self.pipeline.predict(X)
    
    def predict_proba(self, X: list) -> np.ndarray:
        """
        Predict spam probability.
        
        Args:
            X: List of texts
            
        Returns:
            Array of spam probabilities
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        # Return probability of positive class (spam)
        return self.pipeline.predict_proba(X)[:, 1]
    
    def evaluate(
        self,
        X: list,
        y: np.ndarray,
        prefix: str = ''
    ) -> Dict[str, float]:
        """
        Evaluate the model on given data.
        
        Args:
            X: List of texts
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
    
    def get_top_features(self, n: int = 20) -> Dict[str, list]:
        """
        Get top features for spam and ham classes.
        
        Args:
            n: Number of top features per class
            
        Returns:
            Dictionary with 'spam' and 'ham' feature lists
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        tfidf = self.pipeline.named_steps['tfidf']
        classifier = self.pipeline.named_steps['classifier']
        
        feature_names = tfidf.get_feature_names_out()
        
        # For Naive Bayes, higher log probability means more indicative
        # Class 0 = ham, Class 1 = spam
        log_probs = classifier.feature_log_prob_
        
        # Get indices sorted by log probability difference
        spam_indices = np.argsort(log_probs[1] - log_probs[0])[::-1][:n]
        ham_indices = np.argsort(log_probs[0] - log_probs[1])[::-1][:n]
        
        return {
            'spam': [feature_names[i] for i in spam_indices],
            'ham': [feature_names[i] for i in ham_indices]
        }
    
    def save(self, path: Optional[Union[str, Path]] = None) -> str:
        """
        Save the model to disk.
        
        Args:
            path: Save path (uses default if None)
            
        Returns:
            Path where model was saved
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        if path is None:
            path = MODELS_DIR / "baseline_classifier.pkl"
        else:
            path = Path(path)
        
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, 'wb') as f:
            pickle.dump({
                'pipeline': self.pipeline,
                'max_features': self.max_features,
                'ngram_range': self.ngram_range,
            }, f)
        
        print(f"Model saved to: {path}")
        return str(path)
    
    def load(self, path: Optional[Union[str, Path]] = None) -> 'BaselineSpamClassifier':
        """
        Load the model from disk.
        
        Args:
            path: Model path (uses default if None)
            
        Returns:
            Self for chaining
        """
        if path is None:
            path = MODELS_DIR / "baseline_classifier.pkl"
        else:
            path = Path(path)
        
        with open(path, 'rb') as f:
            data = pickle.load(f)
        
        self.pipeline = data['pipeline']
        self.max_features = data['max_features']
        self.ngram_range = data['ngram_range']
        self.is_trained = True
        
        print(f"Model loaded from: {path}")
        return self
    
    def __repr__(self) -> str:
        status = "trained" if self.is_trained else "untrained"
        return f"BaselineSpamClassifier({status})"
