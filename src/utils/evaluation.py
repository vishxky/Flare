"""
Evaluation metrics and benchmarking utilities.
"""

import time
from typing import Callable, Dict, List, Optional, Tuple, Any

import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    classification_report, roc_curve, precision_recall_curve
)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """
    Compute comprehensive classification metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_proba: Predicted probabilities (optional, for AUC metrics)
        
    Returns:
        Dictionary of metric name -> value
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1_score': f1_score(y_true, y_pred, zero_division=0),
    }
    
    if y_proba is not None:
        metrics['roc_auc'] = roc_auc_score(y_true, y_proba)
        metrics['pr_auc'] = average_precision_score(y_true, y_proba)
    
    return metrics


def compute_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> Dict[str, int]:
    """
    Compute confusion matrix with named components.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        
    Returns:
        Dictionary with TP, TN, FP, FN
    """
    cm = confusion_matrix(y_true, y_pred)
    
    return {
        'true_negatives': int(cm[0, 0]),
        'false_positives': int(cm[0, 1]),
        'false_negatives': int(cm[1, 0]),
        'true_positives': int(cm[1, 1]),
    }


def get_curve_data(
    y_true: np.ndarray,
    y_proba: np.ndarray
) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Get ROC and PR curve data for plotting.
    
    Args:
        y_true: True labels
        y_proba: Predicted probabilities
        
    Returns:
        Dictionary with 'roc' and 'pr' curve data
    """
    # ROC curve
    fpr, tpr, roc_thresholds = roc_curve(y_true, y_proba)
    
    # Precision-Recall curve
    precision, recall, pr_thresholds = precision_recall_curve(y_true, y_proba)
    
    return {
        'roc': (fpr, tpr, roc_thresholds),
        'pr': (precision, recall, pr_thresholds)
    }


def benchmark_latency(
    predict_fn: Callable,
    X_sample: Any,
    n_iterations: int = 10,
    warmup: int = 2
) -> Dict[str, float]:
    """
    Benchmark inference latency.
    
    Args:
        predict_fn: Function to call for prediction
        X_sample: Sample input data
        n_iterations: Number of iterations for timing
        warmup: Number of warmup iterations
        
    Returns:
        Dictionary of latency statistics
    """
    # Warmup
    for _ in range(warmup):
        predict_fn(X_sample)
    
    # Benchmark
    times = []
    for _ in range(n_iterations):
        start = time.perf_counter()
        predict_fn(X_sample)
        end = time.perf_counter()
        times.append(end - start)
    
    times = np.array(times)
    n_samples = len(X_sample) if hasattr(X_sample, '__len__') else 1
    
    return {
        'total_time_mean': float(np.mean(times)),
        'total_time_std': float(np.std(times)),
        'time_per_sample_mean': float(np.mean(times) / n_samples),
        'time_per_sample_std': float(np.std(times) / n_samples),
        'samples_per_second': float(n_samples / np.mean(times)),
        'n_samples': n_samples,
        'n_iterations': n_iterations,
    }


def compare_models(
    results: Dict[str, Dict[str, float]],
    metrics: Optional[List[str]] = None
) -> str:
    """
    Generate a comparison table of multiple models.
    
    Args:
        results: Dictionary of model_name -> metrics dict
        metrics: List of metrics to include (all if None)
        
    Returns:
        Formatted string table
    """
    if not results:
        return "No results to compare"
    
    # Get all metrics if not specified
    if metrics is None:
        metrics = list(list(results.values())[0].keys())
    
    # Build table
    lines = []
    
    # Header
    header = "| Model | " + " | ".join(metrics) + " |"
    separator = "|" + "---|" * (len(metrics) + 1)
    lines.append(header)
    lines.append(separator)
    
    # Data rows
    for model_name, model_metrics in results.items():
        row_values = []
        for m in metrics:
            val = model_metrics.get(m, 'N/A')
            if isinstance(val, float):
                row_values.append(f"{val:.4f}")
            else:
                row_values.append(str(val))
        
        row = f"| {model_name} | " + " | ".join(row_values) + " |"
        lines.append(row)
    
    return "\n".join(lines)


def print_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: Optional[List[str]] = None
) -> str:
    """
    Generate and print sklearn classification report.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        target_names: Names for classes
        
    Returns:
        Classification report string
    """
    if target_names is None:
        target_names = ['ham', 'spam']
    
    report = classification_report(y_true, y_pred, target_names=target_names)
    print(report)
    return report
