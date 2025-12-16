"""
Structural feature extraction for email texts.
Extracts handcrafted features that transformers often miss.
"""

import re
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.config import get_config


# Suspicious keywords commonly found in spam
SPAM_KEYWORDS = [
    # Money/Prize related
    "lottery", "winner", "congratulations", "prize", "million", "dollars",
    "cash", "money", "reward", "jackpot", "billion",
    
    # Urgency
    "urgent", "immediately", "act now", "limited time", "expires", "hurry",
    "don't delay", "deadline", "last chance", "final notice",
    
    # Action request
    "click here", "click below", "click now", "sign up", "subscribe",
    "register", "order now", "buy now", "apply now",
    
    # Account/Security
    "verify", "confirm", "update", "account", "password", "login",
    "security", "suspended", "unauthorized", "locked",
    
    # Financial
    "bank", "credit card", "wire transfer", "western union", "bitcoin",
    "investment", "loan", "mortgage", "debt", "tax",
    
    # Scam patterns
    "nigerian", "prince", "inheritance", "beneficiary", "attorney",
    "diplomat", "orphan", "widow", "deceased",
    
    # Free offers
    "free", "no cost", "no obligation", "risk free", "guarantee",
    "100%", "absolutely free", "complimentary",
    
    # Adult/Pharmaceutical
    "viagra", "cialis", "pharmacy", "prescription", "pills",
    "weight loss", "diet", "enlargement",
]


class StructuralFeatureExtractor:
    """
    Extracts structural/handcrafted features from email texts.
    
    These features capture patterns that transformer models might miss,
    such as character-level statistics and spam-indicative patterns.
    """
    
    def __init__(self, spam_keywords: Optional[List[str]] = None):
        """
        Initialize the structural feature extractor.
        
        Args:
            spam_keywords: Custom list of spam keywords (uses default if None)
        """
        self.spam_keywords = spam_keywords or SPAM_KEYWORDS
        
        # Compile regex patterns for efficiency
        self.url_pattern = re.compile(
            r'https?://[^\s<>"\']+|www\.[^\s<>"\']+',
            re.IGNORECASE
        )
        self.email_pattern = re.compile(
            r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}',
            re.IGNORECASE
        )
        self.html_pattern = re.compile(r'<[^>]+>')
        
    def extract_features(self, text: str) -> Dict[str, float]:
        """
        Extract all structural features from a single text.
        
        Args:
            text: Input text string
            
        Returns:
            Dictionary of feature name -> value
        """
        if not isinstance(text, str) or len(text) == 0:
            return self._empty_features()
        
        features = {}
        
        # Length features
        features['char_count'] = len(text)
        words = text.split()
        features['word_count'] = len(words)
        
        if features['word_count'] > 0:
            features['avg_word_length'] = sum(len(w) for w in words) / len(words)
        else:
            features['avg_word_length'] = 0.0
        
        # Punctuation density (! $ ? per 100 characters)
        punct_chars = sum(1 for c in text if c in '!$?')
        features['punctuation_density'] = (punct_chars / len(text)) * 100 if len(text) > 0 else 0.0
        
        # Caps ratio (percentage of uppercase letters)
        alpha_chars = sum(1 for c in text if c.isalpha())
        upper_chars = sum(1 for c in text if c.isupper())
        features['caps_ratio'] = (upper_chars / alpha_chars) * 100 if alpha_chars > 0 else 0.0
        
        # URL count
        urls = self.url_pattern.findall(text)
        features['url_count'] = len(urls)
        
        # Email mention count
        emails = self.email_pattern.findall(text)
        features['email_mention_count'] = len(emails)
        
        # Numeric ratio (ratio of digits to total characters)
        digit_chars = sum(1 for c in text if c.isdigit())
        features['numeric_ratio'] = (digit_chars / len(text)) * 100 if len(text) > 0 else 0.0
        
        # HTML tag presence
        html_tags = self.html_pattern.findall(text)
        features['html_tag_presence'] = 1.0 if len(html_tags) > 0 else 0.0
        
        # Spam keyword score (count of spam keywords found)
        text_lower = text.lower()
        keyword_count = sum(1 for kw in self.spam_keywords if kw in text_lower)
        features['spam_keyword_score'] = keyword_count
        
        return features
    
    def _empty_features(self) -> Dict[str, float]:
        """Return dictionary with all features set to 0."""
        return {
            'char_count': 0.0,
            'word_count': 0.0,
            'avg_word_length': 0.0,
            'punctuation_density': 0.0,
            'caps_ratio': 0.0,
            'url_count': 0.0,
            'email_mention_count': 0.0,
            'numeric_ratio': 0.0,
            'html_tag_presence': 0.0,
            'spam_keyword_score': 0.0,
        }
    
    def extract(self, texts: List[str], show_progress: bool = True) -> np.ndarray:
        """
        Extract features for all texts.
        
        Args:
            texts: List of text strings
            show_progress: Whether to show progress (for large datasets)
            
        Returns:
            numpy array of shape (len(texts), num_features)
        """
        from tqdm import tqdm
        
        features_list = []
        
        iterator = texts
        if show_progress and len(texts) > 1000:
            iterator = tqdm(texts, desc="Extracting structural features")
        
        for text in iterator:
            features = self.extract_features(text)
            features_list.append(features)
        
        # Convert to DataFrame for consistent ordering, then to numpy
        df = pd.DataFrame(features_list)
        
        print(f"Extracted {len(df.columns)} structural features for {len(texts)} texts")
        return df.values, list(df.columns)
    
    def extract_to_dataframe(self, texts: List[str]) -> pd.DataFrame:
        """
        Extract features and return as DataFrame.
        
        Args:
            texts: List of text strings
            
        Returns:
            DataFrame with feature columns
        """
        features_list = [self.extract_features(text) for text in texts]
        return pd.DataFrame(features_list)
    
    @property
    def feature_names(self) -> List[str]:
        """Return list of feature names in order."""
        return list(self._empty_features().keys())
    
    @property
    def num_features(self) -> int:
        """Return number of features."""
        return len(self.feature_names)


def fuse_features(
    semantic_embeddings: np.ndarray,
    structural_features: np.ndarray
) -> np.ndarray:
    """
    Fuse semantic and structural features into a single feature matrix.
    
    Args:
        semantic_embeddings: numpy array of shape (N, embedding_dim)
        structural_features: numpy array of shape (N, num_structural)
        
    Returns:
        Combined feature matrix of shape (N, embedding_dim + num_structural)
    """
    if len(semantic_embeddings) != len(structural_features):
        raise ValueError(
            f"Number of samples must match: "
            f"{len(semantic_embeddings)} vs {len(structural_features)}"
        )
    
    fused = np.hstack([semantic_embeddings, structural_features])
    print(f"Fused features shape: {fused.shape}")
    print(f"  Semantic: {semantic_embeddings.shape[1]} dims")
    print(f"  Structural: {structural_features.shape[1]} dims")
    
    return fused
