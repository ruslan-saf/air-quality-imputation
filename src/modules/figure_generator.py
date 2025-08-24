#!/usr/bin/env python3
"""
Figure generator module for creating comparison diagrams.

This module provides functions to create Figure 5 style diagrams showing
DynamicSeq2SeqXGB improvement over best baseline methods.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def create_improvement_figure(df: pd.DataFrame, title: str, out_path: Path) -> Path:
    """
    Create Figure 5 style diagram showing MAE improvement by station and gap length.
    
    Args:
        df: DataFrame with columns ['Station', 'Gap_Length', 'Improvement_%']
        title: Title for the figure (e.g., "Full Compression", "Selective Compression")
        out_path: Path to save the figure
    
    Returns:
        Path to the saved figure
    """
    
    if df.empty:
        raise RuntimeError(f'No data available for {title}')
    
    stations = list(df['Station'].unique())
    stations.sort()
    gaps = sorted(df['Gap_Length'].unique())
    
    ncols = 3
    nrows = int(np.ceil(len(stations) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 4.2 * nrows), sharey=True)
    
    axes = np.atleast_2d(axes)
    
    # Color mapping by sign (green for positive, red for negative)
    def color_for(v: float) -> str:
        return '#2ca02c' if v >= 0 else '#d62728'
    
    for idx, st in enumerate(stations):
        r = idx // ncols
        c = idx % ncols
        ax = axes[r, c]
        sdf = df[df['Station'] == st].copy()
        sdf = sdf.set_index('Gap_Length').reindex(gaps).reset_index()
        
        vals = sdf['Improvement_%'].values
        colors = [color_for(v) if np.isfinite(v) else '#cccccc' for v in vals]
        
        x = np.arange(len(gaps))
        bars = ax.bar(x, vals, color=colors, alpha=0.85)
        ax.axhline(0, color='black', linestyle='--', linewidth=1.0, alpha=0.7)
        
        ax.set_xticks(x)
        ax.set_xticklabels([str(g) for g in gaps])
        ax.set_title(f'{st}', fontsize=12)
        ax.grid(True, axis='y', alpha=0.3)
        
        # Annotate bars
        for xi, v in zip(x, vals):
            if np.isfinite(v):
                va = 'bottom' if v >= 0 else 'top'
                offset = 0.8 if v >= 0 else -0.8
                ax.text(xi, v + offset, f'{v:.1f}%', ha='center', va=va, fontsize=9)
        
        if c == 0:
            ax.set_ylabel('MAE improvement (%)')
        if r == nrows - 1:
            ax.set_xlabel('Gap length (hours)')
    
    # Hide unused axes
    total_axes = nrows * ncols
    for k in range(len(stations), total_axes):
        r = k // ncols
        c = k % ncols
        fig.delaxes(axes[r, c])
    
    # No main title (per article requirement to remove title on the diagram)
    
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(out_path, dpi=600, bbox_inches='tight')
    plt.close(fig)
    
    # Print summary statistics
    total_tests = len(df)
    positive_improvements = (df['Improvement_%'] > 0).sum()
    negative_improvements = (df['Improvement_%'] < 0).sum()
    zero_improvements = (df['Improvement_%'] == 0).sum()
    
    print(f'{title} - Total tests: {total_tests}, Positive improvements: {positive_improvements}, Negative: {negative_improvements}, Zero: {zero_improvements}')
    
    return out_path


def create_figure5_from_summary(summary_df: pd.DataFrame, compression_type: str, output_dir: Path = None) -> Path:
    """
    Create Figure 5 diagram from summary DataFrame.
    
    Args:
        summary_df: DataFrame with improvement data
        compression_type: "Full" or "Selective"
        output_dir: Directory to save the figure (default: outputs/figures)
    
    Returns:
        Path to the saved figure
    """
    
    if output_dir is None:
        output_dir = Path('outputs/figures')
    
    # Determine output filename
    if compression_type.lower() == "full":
        filename = "figure5a_full_compression_comparison.png"
    elif compression_type.lower() == "selective":
        filename = "figure5b_selective_compression_comparison.png"
    else:
        raise ValueError("compression_type must be 'Full' or 'Selective'")
    
    out_path = output_dir / filename
    
    # Create the figure
    return create_improvement_figure(summary_df, f"{compression_type} Compression", out_path)
