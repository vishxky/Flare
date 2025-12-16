"""
Visualization utilities for model evaluation and data exploration.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve, auc

from src.config import FIGURES_DIR


# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


def save_figure(fig: plt.Figure, name: str, dpi: int = 150) -> str:
    """
    Save figure to artifacts directory.
    
    Args:
        fig: Matplotlib figure
        name: Filename (without extension)
        dpi: Resolution
        
    Returns:
        Path to saved figure
    """
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path, dpi=dpi, bbox_inches='tight', facecolor='white')
    print(f"Figure saved: {path}")
    return str(path)


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: Optional[List[str]] = None,
    title: str = "Confusion Matrix",
    save_name: Optional[str] = None,
    figsize: Tuple[int, int] = (8, 6)
) -> plt.Figure:
    """
    Plot confusion matrix heatmap.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        labels: Class names
        title: Plot title
        save_name: If provided, save figure with this name
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    if labels is None:
        labels = ['Ham', 'Spam']
    
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
        cbar_kws={'label': 'Count'}
    )
    
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    # Add percentages
    total = cm.sum()
    for i in range(2):
        for j in range(2):
            percentage = cm[i, j] / total * 100
            ax.text(
                j + 0.5, i + 0.7, 
                f'({percentage:.1f}%)',
                ha='center', va='center',
                fontsize=10, color='gray'
            )
    
    plt.tight_layout()
    
    if save_name:
        save_figure(fig, save_name)
    
    return fig


def plot_roc_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    model_name: str = "Model",
    ax: Optional[plt.Axes] = None,
    color: Optional[str] = None
) -> plt.Axes:
    """
    Plot ROC curve for a single model.
    
    Args:
        y_true: True labels
        y_proba: Predicted probabilities
        model_name: Name for legend
        ax: Existing axes to plot on
        color: Line color
        
    Returns:
        Matplotlib axes
    """
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)
    
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 6))
    
    ax.plot(
        fpr, tpr,
        label=f'{model_name} (AUC = {roc_auc:.4f})',
        color=color,
        linewidth=2
    )
    
    return ax


def plot_roc_comparison(
    results: Dict[str, Tuple[np.ndarray, np.ndarray]],
    title: str = "ROC Curve Comparison",
    save_name: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 8)
) -> plt.Figure:
    """
    Plot ROC curves for multiple models.
    
    Args:
        results: Dict of model_name -> (y_true, y_proba)
        title: Plot title
        save_name: If provided, save figure with this name
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    colors = plt.cm.Set2(np.linspace(0, 1, len(results)))
    
    for (model_name, (y_true, y_proba)), color in zip(results.items(), colors):
        plot_roc_curve(y_true, y_proba, model_name, ax, color)
    
    # Diagonal line
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
    
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_name:
        save_figure(fig, save_name)
    
    return fig


def plot_pr_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    model_name: str = "Model",
    ax: Optional[plt.Axes] = None,
    color: Optional[str] = None
) -> plt.Axes:
    """
    Plot Precision-Recall curve for a single model.
    
    Args:
        y_true: True labels
        y_proba: Predicted probabilities
        model_name: Name for legend
        ax: Existing axes to plot on
        color: Line color
        
    Returns:
        Matplotlib axes
    """
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    pr_auc = auc(recall, precision)
    
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 6))
    
    ax.plot(
        recall, precision,
        label=f'{model_name} (AUC = {pr_auc:.4f})',
        color=color,
        linewidth=2
    )
    
    return ax


def plot_pr_comparison(
    results: Dict[str, Tuple[np.ndarray, np.ndarray]],
    title: str = "Precision-Recall Curve Comparison",
    save_name: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 8)
) -> plt.Figure:
    """
    Plot PR curves for multiple models.
    
    Args:
        results: Dict of model_name -> (y_true, y_proba)
        title: Plot title
        save_name: If provided, save figure with this name
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    colors = plt.cm.Set2(np.linspace(0, 1, len(results)))
    
    for (model_name, (y_true, y_proba)), color in zip(results.items(), colors):
        plot_pr_curve(y_true, y_proba, model_name, ax, color)
    
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('Recall', fontsize=12)
    ax.set_ylabel('Precision', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='lower left', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_name:
        save_figure(fig, save_name)
    
    return fig


def plot_feature_importance(
    importance: Dict[str, float],
    top_n: int = 20,
    title: str = "Feature Importance",
    save_name: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 8)
) -> plt.Figure:
    """
    Plot feature importance bar chart.
    
    Args:
        importance: Dict of feature_name -> importance
        top_n: Number of top features to show
        title: Plot title
        save_name: If provided, save figure with this name
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    # Sort by importance
    sorted_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:top_n]
    features, values = zip(*sorted_features)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    y_pos = np.arange(len(features))
    
    bars = ax.barh(y_pos, values, color=plt.cm.viridis(np.linspace(0.2, 0.8, len(features))))
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(features)
    ax.invert_yaxis()
    ax.set_xlabel('Importance', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    # Add value labels
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
            f'{val:.2f}',
            va='center', fontsize=9
        )
    
    plt.tight_layout()
    
    if save_name:
        save_figure(fig, save_name)
    
    return fig


def plot_class_distribution(
    labels: np.ndarray,
    class_names: Optional[List[str]] = None,
    title: str = "Class Distribution",
    save_name: Optional[str] = None,
    figsize: Tuple[int, int] = (8, 6)
) -> plt.Figure:
    """
    Plot class distribution pie chart.
    
    Args:
        labels: Array of labels
        class_names: Names for classes
        title: Plot title
        save_name: If provided, save figure with this name
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    if class_names is None:
        class_names = ['Ham', 'Spam']
    
    unique, counts = np.unique(labels, return_counts=True)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    colors = ['#2ecc71', '#e74c3c']  # Green for ham, red for spam
    explode = (0.02, 0.02)
    
    wedges, texts, autotexts = ax.pie(
        counts,
        labels=class_names,
        autopct='%1.1f%%',
        colors=colors,
        explode=explode,
        startangle=90,
        shadow=True
    )
    
    # Style
    for autotext in autotexts:
        autotext.set_fontsize(12)
        autotext.set_fontweight('bold')
    
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    # Add count legend
    legend_labels = [f'{name}: {count:,}' for name, count in zip(class_names, counts)]
    ax.legend(wedges, legend_labels, loc='lower right', fontsize=10)
    
    plt.tight_layout()
    
    if save_name:
        save_figure(fig, save_name)
    
    return fig


def plot_metrics_comparison(
    results: Dict[str, Dict[str, float]],
    metrics: Optional[List[str]] = None,
    title: str = "Model Metrics Comparison",
    save_name: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 6)
) -> plt.Figure:
    """
    Plot grouped bar chart comparing metrics across models.
    
    Args:
        results: Dict of model_name -> metrics dict
        metrics: List of metrics to compare
        title: Plot title
        save_name: If provided, save figure with this name
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    if metrics is None:
        metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
    
    model_names = list(results.keys())
    n_models = len(model_names)
    n_metrics = len(metrics)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    x = np.arange(n_metrics)
    width = 0.8 / n_models
    
    colors = plt.cm.Set2(np.linspace(0, 1, n_models))
    
    for i, (model_name, model_results) in enumerate(results.items()):
        values = [model_results.get(m, 0) for m in metrics]
        offset = (i - n_models/2 + 0.5) * width
        bars = ax.bar(x + offset, values, width, label=model_name, color=colors[i])
        
        # Add value labels on bars
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{val:.3f}',
                ha='center', va='bottom', fontsize=8, rotation=45
            )
    
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace('_', ' ').title() for m in metrics])
    ax.legend(loc='lower right')
    ax.set_ylim(0, 1.15)
    ax.grid(True, axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    if save_name:
        save_figure(fig, save_name)
    
    return fig
