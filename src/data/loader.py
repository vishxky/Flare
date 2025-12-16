"""
Data loader for the Enron Spam Dataset.
Handles loading from CSV and basic data preparation.
"""

import pandas as pd
from pathlib import Path
from typing import Optional, Tuple
from sklearn.model_selection import train_test_split

from src.config import get_config, RAW_DATA_DIR


def load_enron_dataset(csv_path: Optional[str] = None) -> pd.DataFrame:
    """
    Load the Enron spam dataset from CSV file.
    
    Args:
        csv_path: Path to the CSV file. If None, uses config default.
        
    Returns:
        DataFrame with columns: text, label, date
    """
    config = get_config()
    
    if csv_path is None:
        csv_path = Path(config.data.get('csv_path', 'data/raw/enron_spam_data.csv'))
        # Handle relative paths
        if not csv_path.is_absolute():
            csv_path = Path(__file__).parent.parent.parent / csv_path
    else:
        csv_path = Path(csv_path)
    
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {csv_path}")
    
    # Load CSV
    df = pd.read_csv(csv_path, encoding='utf-8')
    
    # Rename columns for consistency
    column_mapping = {
        'Message ID': 'message_id',
        'Subject': 'subject',
        'Message': 'message',
        'Spam/Ham': 'label_str',
        'Date': 'date'
    }
    df = df.rename(columns=column_mapping)
    
    # Combine subject and message into single text field
    df['subject'] = df['subject'].fillna('')
    df['message'] = df['message'].fillna('')
    df['text'] = df['subject'] + ' ' + df['message']
    df['text'] = df['text'].str.strip()
    
    # Convert labels to binary (1 = spam, 0 = ham)
    df['label'] = (df['label_str'].str.lower() == 'spam').astype(int)
    
    # Select final columns
    df = df[['message_id', 'text', 'label', 'label_str', 'date']]
    
    print(f"Loaded {len(df)} emails")
    print(f"  Spam: {df['label'].sum()} ({df['label'].mean()*100:.1f}%)")
    print(f"  Ham: {(1-df['label']).sum()} ({(1-df['label'].mean())*100:.1f}%)")
    
    return df


def prepare_train_test_split(
    df: pd.DataFrame,
    test_size: Optional[float] = None,
    random_state: Optional[int] = None
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Perform stratified train/test split.
    
    Args:
        df: Input DataFrame with 'text' and 'label' columns
        test_size: Proportion of test set (default from config)
        random_state: Random seed for reproducibility
        
    Returns:
        Tuple of (train_df, test_df)
    """
    config = get_config()
    
    if test_size is None:
        test_size = 1 - config.data.get('train_split', 0.8)
    
    if random_state is None:
        random_state = config.data.get('random_seed', 42)
    
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df['label']
    )
    
    print(f"Train set: {len(train_df)} emails")
    print(f"Test set: {len(test_df)} emails")
    print(f"Train spam ratio: {train_df['label'].mean()*100:.1f}%")
    print(f"Test spam ratio: {test_df['label'].mean()*100:.1f}%")
    
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def get_data_statistics(df: pd.DataFrame) -> dict:
    """
    Compute statistics about the dataset.
    
    Args:
        df: DataFrame with 'text' and 'label' columns
        
    Returns:
        Dictionary of statistics
    """
    text_lengths = df['text'].str.len()
    word_counts = df['text'].str.split().str.len()
    
    return {
        'total_samples': len(df),
        'spam_count': int(df['label'].sum()),
        'ham_count': int((1 - df['label']).sum()),
        'spam_ratio': float(df['label'].mean()),
        'avg_text_length': float(text_lengths.mean()),
        'median_text_length': float(text_lengths.median()),
        'max_text_length': int(text_lengths.max()),
        'min_text_length': int(text_lengths.min()),
        'avg_word_count': float(word_counts.mean()),
        'median_word_count': float(word_counts.median()),
    }
