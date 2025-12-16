"""
Text preprocessor for email data.
Performs minimal cleaning to preserve natural language structure for transformers.
"""

import re
import unicodedata
from typing import List, Optional

import pandas as pd

from src.config import get_config


class TextPreprocessor:
    """
    Minimal text preprocessor for email data.
    
    Design principle: Transformers work best with natural text.
    We only fix encoding issues and normalize whitespace.
    NO stopword removal, NO stemming, NO lowercasing.
    """
    
    def __init__(self, min_text_length: Optional[int] = None):
        """
        Initialize preprocessor.
        
        Args:
            min_text_length: Minimum text length to keep (default from config)
        """
        config = get_config()
        self.min_text_length = min_text_length or config.data.get('min_text_length', 10)
    
    def fix_encoding(self, text: str) -> str:
        """
        Fix common encoding issues in text.
        
        Args:
            text: Input text string
            
        Returns:
            Text with encoding issues fixed
        """
        if not isinstance(text, str):
            return ""
        
        # Normalize unicode characters
        text = unicodedata.normalize('NFKC', text)
        
        # Replace common problematic characters
        replacements = {
            '\x00': '',      # Null bytes
            '\r\n': '\n',    # Windows line endings
            '\r': '\n',      # Old Mac line endings
            '\t': ' ',       # Tabs to spaces
            '\xa0': ' ',     # Non-breaking space
            '\u200b': '',    # Zero-width space
        }
        
        for old, new in replacements.items():
            text = text.replace(old, new)
        
        return text
    
    def normalize_whitespace(self, text: str) -> str:
        """
        Normalize whitespace in text.
        
        Args:
            text: Input text string
            
        Returns:
            Text with normalized whitespace
        """
        if not isinstance(text, str):
            return ""
        
        # Replace multiple spaces with single space
        text = re.sub(r' +', ' ', text)
        
        # Replace multiple newlines with double newline (preserve paragraph structure)
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        # Strip leading/trailing whitespace
        text = text.strip()
        
        return text
    
    def clean_email_artifacts(self, text: str) -> str:
        """
        Clean common email artifacts while preserving content.
        
        Args:
            text: Input text string
            
        Returns:
            Cleaned text
        """
        if not isinstance(text, str):
            return ""
        
        # Remove email headers that got included in body (optional, be gentle)
        # Only remove if they appear at the very start
        header_pattern = r'^(From:|To:|Cc:|Bcc:|Subject:|Date:|Sent:).*?\n'
        
        # Remove excessive quoted reply markers
        text = re.sub(r'^>+\s*', '', text, flags=re.MULTILINE)
        
        # Remove common forwarded message markers
        text = re.sub(r'-{3,}\s*(Original Message|Forwarded|Begin forwarded).*?-{3,}', 
                      '', text, flags=re.IGNORECASE | re.DOTALL)
        
        return text
    
    def preprocess(self, text: str) -> str:
        """
        Apply all preprocessing steps.
        
        Args:
            text: Input text string
            
        Returns:
            Preprocessed text
        """
        text = self.fix_encoding(text)
        text = self.normalize_whitespace(text)
        # Note: We intentionally don't call clean_email_artifacts by default
        # as preserving email context can help with spam detection
        return text
    
    def preprocess_dataframe(self, df: pd.DataFrame, text_column: str = 'text') -> pd.DataFrame:
        """
        Preprocess all texts in a DataFrame.
        
        Args:
            df: Input DataFrame
            text_column: Name of column containing text
            
        Returns:
            DataFrame with preprocessed text and filtered rows
        """
        df = df.copy()
        
        # Apply preprocessing
        df[text_column] = df[text_column].apply(self.preprocess)
        
        # Remove empty or too short texts
        original_len = len(df)
        df = df[df[text_column].str.len() >= self.min_text_length]
        
        removed = original_len - len(df)
        if removed > 0:
            print(f"Removed {removed} samples with text length < {self.min_text_length}")
        
        return df.reset_index(drop=True)


def preprocess_texts(texts: List[str]) -> List[str]:
    """
    Convenience function to preprocess a list of texts.
    
    Args:
        texts: List of text strings
        
    Returns:
        List of preprocessed texts
    """
    preprocessor = TextPreprocessor()
    return [preprocessor.preprocess(text) for text in texts]
