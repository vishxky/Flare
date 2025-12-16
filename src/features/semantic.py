"""
Semantic feature extraction using BERT-based models.
Extracts [CLS] token embeddings for email texts.
"""

import hashlib
from pathlib import Path
from typing import List, Optional, Union

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from src.config import get_config, EMBEDDINGS_DIR


class SemanticFeatureExtractor:
    """
    Extracts semantic features using BERT-based models.
    
    Features:
    - Batch processing for efficiency
    - Automatic GPU detection and usage
    - Embedding caching to disk for faster iterations
    - Support for multiple model architectures (DistilBERT, Indic-BERT, etc.)
    """
    
    def __init__(
        self,
        model_name: Optional[str] = None,
        cache_dir: Optional[str] = None,
        use_cache: bool = True,
        device: Optional[str] = None
    ):
        """
        Initialize the semantic feature extractor.
        
        Args:
            model_name: HuggingFace model name (default from config)
            cache_dir: Directory to cache embeddings
            use_cache: Whether to use/save cached embeddings
            device: Device to use ('cuda', 'cpu', or None for auto)
        """
        config = get_config()
        
        self.model_name = model_name or config.embedding.get('model_name', 'distilbert-base-uncased')
        self.cache_dir = Path(cache_dir) if cache_dir else EMBEDDINGS_DIR
        self.use_cache = use_cache
        
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print(f"Loading model: {self.model_name}")
        print(f"Using device: {self.device}")
        
        # Load model and tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()  # Set to evaluation mode
        
        # Get embedding dimension
        self.embedding_dim = self.model.config.hidden_size
        print(f"Embedding dimension: {self.embedding_dim}")
    
    def _get_cache_path(self, texts_hash: str) -> Path:
        """Generate cache file path based on content hash."""
        model_safe_name = self.model_name.replace('/', '_')
        return self.cache_dir / f"embeddings_{model_safe_name}_{texts_hash}.npy"
    
    def _compute_hash(self, texts: List[str]) -> str:
        """Compute hash of texts for caching."""
        combined = '\n'.join(texts)
        return hashlib.md5(combined.encode()).hexdigest()[:16]
    
    def _load_cached(self, texts: List[str]) -> Optional[np.ndarray]:
        """Try to load cached embeddings."""
        if not self.use_cache:
            return None
        
        texts_hash = self._compute_hash(texts)
        cache_path = self._get_cache_path(texts_hash)
        
        if cache_path.exists():
            print(f"Loading cached embeddings from: {cache_path}")
            return np.load(cache_path)
        
        return None
    
    def _save_cache(self, texts: List[str], embeddings: np.ndarray) -> None:
        """Save embeddings to cache."""
        if not self.use_cache:
            return
        
        texts_hash = self._compute_hash(texts)
        cache_path = self._get_cache_path(texts_hash)
        
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, embeddings)
        print(f"Cached embeddings to: {cache_path}")
    
    def extract_batch(
        self,
        texts: List[str],
        max_length: Optional[int] = None
    ) -> np.ndarray:
        """
        Extract embeddings for a batch of texts.
        
        Args:
            texts: List of text strings
            max_length: Maximum token length (default from config)
            
        Returns:
            numpy array of shape (len(texts), embedding_dim)
        """
        config = get_config()
        max_length = max_length or config.embedding.get('max_length', 512)
        
        # Tokenize
        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors='pt'
        )
        
        # Move to device
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Extract embeddings
        with torch.no_grad():
            outputs = self.model(**inputs)
            # Get [CLS] token embedding (first token)
            embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        
        return embeddings
    
    def extract(
        self,
        texts: List[str],
        batch_size: Optional[int] = None,
        max_length: Optional[int] = None,
        show_progress: bool = True
    ) -> np.ndarray:
        """
        Extract embeddings for all texts with batching and progress bar.
        
        Args:
            texts: List of text strings
            batch_size: Batch size for processing (default from config)
            max_length: Maximum token length
            show_progress: Whether to show progress bar
            
        Returns:
            numpy array of shape (len(texts), embedding_dim)
        """
        config = get_config()
        batch_size = batch_size or config.embedding.get('batch_size', 32)
        
        # Try to load from cache
        cached = self._load_cached(texts)
        if cached is not None:
            return cached
        
        print(f"Extracting embeddings for {len(texts)} texts...")
        print(f"Batch size: {batch_size}, Max length: {max_length or config.embedding.get('max_length', 512)}")
        
        all_embeddings = []
        
        # Process in batches
        iterator = range(0, len(texts), batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc="Extracting embeddings")
        
        for i in iterator:
            batch_texts = texts[i:i + batch_size]
            batch_embeddings = self.extract_batch(batch_texts, max_length)
            all_embeddings.append(batch_embeddings)
        
        embeddings = np.vstack(all_embeddings)
        
        # Cache results
        self._save_cache(texts, embeddings)
        
        print(f"Extracted embeddings shape: {embeddings.shape}")
        return embeddings
    
    def __repr__(self) -> str:
        return f"SemanticFeatureExtractor(model={self.model_name}, device={self.device})"


def get_semantic_extractor(
    model_type: str = 'english'
) -> SemanticFeatureExtractor:
    """
    Factory function to get a semantic feature extractor.
    
    Args:
        model_type: 'english' for DistilBERT, 'indic' for Indic-BERT
        
    Returns:
        SemanticFeatureExtractor instance
    """
    config = get_config()
    
    model_names = {
        'english': config.embedding.get('model_name', 'distilbert-base-uncased'),
        'indic': config.embedding.get('indic_model_name', 'ai4bharat/indic-bert'),
    }
    
    model_name = model_names.get(model_type, model_type)
    return SemanticFeatureExtractor(model_name=model_name)
