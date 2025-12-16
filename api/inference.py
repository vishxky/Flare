"""
Inference pipeline for production use.
Handles model loading and prediction with both semantic and structural features.
"""

import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from src.config import get_config, MODELS_DIR
from src.data.preprocessor import TextPreprocessor
from src.features.semantic import SemanticFeatureExtractor
from src.features.structural import StructuralFeatureExtractor, fuse_features
from src.models.hybrid_classifier import HybridSpamClassifier


class SpamInferencePipeline:
    """
    End-to-end inference pipeline for spam detection.
    
    Combines:
    - Text preprocessing
    - Semantic feature extraction (BERT)
    - Structural feature extraction
    - LightGBM classification
    """
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        embedding_model: Optional[str] = None,
        use_gpu: bool = True
    ):
        """
        Initialize the inference pipeline.
        
        Args:
            model_path: Path to trained LightGBM model
            embedding_model: HuggingFace model name for embeddings
            use_gpu: Whether to use GPU for BERT inference
        """
        config = get_config()
        
        print("Initializing FLARE inference pipeline...")
        
        # Initialize components
        self.preprocessor = TextPreprocessor()
        
        # Semantic extractor
        embedding_model = embedding_model or config.embedding.get('model_name')
        device = 'cuda' if use_gpu else 'cpu'
        
        print(f"Loading embedding model: {embedding_model}")
        self.semantic_extractor = SemanticFeatureExtractor(
            model_name=embedding_model,
            use_cache=False,  # Don't cache in production
            device=device
        )
        
        # Structural extractor
        self.structural_extractor = StructuralFeatureExtractor()
        
        # Load classifier
        model_path = model_path or (MODELS_DIR / "hybrid_classifier.txt")
        print(f"Loading classifier: {model_path}")
        self.classifier = HybridSpamClassifier().load(model_path)
        
        print("Pipeline ready!")
    
    def preprocess(self, texts: List[str]) -> List[str]:
        """Preprocess texts."""
        return [self.preprocessor.preprocess(t) for t in texts]
    
    def extract_features(self, texts: List[str]) -> np.ndarray:
        """Extract combined features."""
        # Semantic features
        semantic = self.semantic_extractor.extract(
            texts, 
            batch_size=8,
            show_progress=False
        )
        
        # Structural features
        structural, _ = self.structural_extractor.extract(texts, show_progress=False)
        
        # Fuse
        return fuse_features(semantic, structural)
    
    def predict(self, subject: str, body: str) -> Tuple[str, float, float]:
        """
        Predict spam/ham for a single email.
        
        Args:
            subject: Email subject
            body: Email body
            
        Returns:
            Tuple of (prediction, confidence, spam_probability)
        """
        # Combine and preprocess
        text = f"{subject} {body}".strip()
        text = self.preprocessor.preprocess(text)
        
        # Extract features
        features = self.extract_features([text])
        
        # Predict
        proba = self.classifier.predict_proba(features)[0]
        pred = "spam" if proba >= 0.5 else "ham"
        confidence = proba if proba >= 0.5 else 1 - proba
        
        return pred, float(confidence), float(proba)
    
    def predict_batch(
        self, 
        emails: List[Tuple[str, str]]
    ) -> List[Tuple[str, float, float]]:
        """
        Predict spam/ham for multiple emails.
        
        Args:
            emails: List of (subject, body) tuples
            
        Returns:
            List of (prediction, confidence, spam_probability) tuples
        """
        # Combine and preprocess
        texts = [self.preprocessor.preprocess(f"{s} {b}".strip()) for s, b in emails]
        
        # Extract features
        features = self.extract_features(texts)
        
        # Predict
        probas = self.classifier.predict_proba(features)
        
        results = []
        for proba in probas:
            pred = "spam" if proba >= 0.5 else "ham"
            confidence = proba if proba >= 0.5 else 1 - proba
            results.append((pred, float(confidence), float(proba)))
        
        return results


# Singleton instance for API
_pipeline: Optional[SpamInferencePipeline] = None


def get_pipeline() -> SpamInferencePipeline:
    """Get or create the inference pipeline singleton."""
    global _pipeline
    
    if _pipeline is None:
        _pipeline = SpamInferencePipeline()
    
    return _pipeline


def reset_pipeline() -> None:
    """Reset the pipeline (for testing)."""
    global _pipeline
    _pipeline = None
