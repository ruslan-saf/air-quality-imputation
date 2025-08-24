#!/usr/bin/env python3
"""
Compression Strategy Comparison Analysis.

This script creates:
1. Table 8: Direct comparison of full vs selective compression strategies
2. Figure 6: Heatmap showing performance advantage by station and gap length
3. Figure 7: MAE vs gap length dependency across stations
4. Figure S3: Multi-station scatter plots (actual vs predicted)

Data sources:
- outputs/tables/table6_full_compression_results.xlsx
- outputs/tables/table7_selective_compression_results.xlsx
- scatter data from external directory (optional)

Outputs:
- outputs/tables/table8_full_vs_selective_direct_comparison.xlsx
- outputs/figures/figure6_strategy_advantage_heatmap.png
- outputs/figures/figure7_mae_gap_length_dependency.png
- outputs/figures/supplementary/figure_s3_all_stations_scatter_combined.png
"""

from pathlib import Path
from typing import Tuple, Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from math import erf, sqrt
import os
import warnings
warnings.filterwarnings('ignore')


# File paths
FULL_RESULTS = Path('outputs/tables/table6_full_compression_results.xlsx')
SEL_RESULTS = Path('outputs/tables/table7_selective_compression_results.xlsx')
TABLE8_OUTPUT = Path('outputs/tables/table8_full_vs_selective_direct_comparison.xlsx')
FIGURE6_OUTPUT = Path('outputs/figures/figure6_strategy_advantage_heatmap.png')
FIGURE7_OUTPUT = Path('outputs/figures/figure7_mae_gap_length_dependency.png')
FIGURES3_OUTPUT = Path('outputs/figures/supplementary/figure_s3_all_stations_scatter_combined.png')

# Constants
STATIONS = ['app_center', 'app_2pavlodar', 'app_pspu', 'app_zaton']
ALL_STATIONS = {
    'app_center': 'Center',
    'app_2pavlodar': '2Pavlodar', 
    'app_pspu': 'PSPU',
    'app_metallurg': 'Metallurg',
    'app_zaton': 'Zaton'
}
GAPS = [5, 12, 24, 48, 72]
N_RUNS_DEFAULT = 10

# Scatter plot configuration
SCATTER_COLORS = ['#1f77b4', '#2ca02c', '#ffaa00', '#ff7f0e', '#d62728']  # Professional palette
SCATTER_COLOR_MAP = dict(zip(GAPS, SCATTER_COLORS))


def parse_mae_value(mae_str: str) -> float:
    """Parse MAE value from string format like '5.63 ± 0.95' or '5.63'"""
    if pd.isna(mae_str):
        return np.nan
    
    s = str(mae_str)
    if '±' in s:
        return float(s.split('±')[0].strip())
    else:
        return float(s)


def load_compression_results() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load full and selective compression results"""
    
    if not FULL_RESULTS.exists():
        raise FileNotFoundError(f"Missing file: {FULL_RESULTS}")
    if not SEL_RESULTS.exists():
        raise FileNotFoundError(f"Missing file: {SEL_RESULTS}")
    
    full_df = pd.read_excel(FULL_RESULTS)
    sel_df = pd.read_excel(SEL_RESULTS)
    
    return full_df, sel_df


def create_table8(full_df: pd.DataFrame, sel_df: pd.DataFrame) -> pd.DataFrame:
    """Create Table 8: Direct comparison of compression strategies"""
    
    comparison_data = []
    
    for station in STATIONS:
        for gap in GAPS:
            # Get full compression data
            full_row = full_df[(full_df['Station'] == station) & (full_df['Gap_Length'] == gap)]
            sel_row = sel_df[(sel_df['Station'] == station) & (sel_df['Gap_Length'] == gap)]
            
            if full_row.empty or sel_row.empty:
                continue
            
            # Parse MAE values
            full_mae = parse_mae_value(full_row.iloc[0]['DynamicSeq2SeqXGB_MAE'])
            sel_mae = parse_mae_value(sel_row.iloc[0]['DynamicSeq2SeqXGB_MAE'])
            
            if pd.isna(full_mae) or pd.isna(sel_mae):
                continue
            
            # Determine superior strategy
            if full_mae < sel_mae:
                superior_strategy = 'Full'
                improvement = (sel_mae - full_mae) / full_mae * 100.0
            else:
                superior_strategy = 'Selective'
                improvement = (full_mae - sel_mae) / sel_mae * 100.0
            
            comparison_data.append({
                'Station': station,
                'Gap Length (hours)': gap,
                'Full Compression MAE': round(full_mae, 2),
                'Selective Compression MAE': round(sel_mae, 2),
                'Superior Strategy': superior_strategy,
                'Improvement (%)': round(improvement, 1)
            })
    
    # Create DataFrame
    table8_df = pd.DataFrame(comparison_data)
    
    # Add summary row
    full_wins = (table8_df['Superior Strategy'] == 'Full').sum()
    sel_wins = (table8_df['Superior Strategy'] == 'Selective').sum()
    total = len(table8_df)
    
    summary_row = pd.DataFrame([{
        'Station': 'Summary',
        'Gap Length (hours)': '',
        'Full Compression MAE': f'Full wins: {full_wins}/{total} ({full_wins/total*100:.0f}%)',
        'Selective Compression MAE': f'Selective wins: {sel_wins}/{total} ({sel_wins/total*100:.0f}%)',
        'Superior Strategy': '',
        'Improvement (%)': ''
    }])
    
    table8_df = pd.concat([table8_df, summary_row], ignore_index=True)
    
    return table8_df


def save_table8(table8_df: pd.DataFrame) -> Path:
    """Save Table 8 to Excel"""
    TABLE8_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    table8_df.to_excel(TABLE8_OUTPUT, index=False)
    print(f"✅ Table 8 saved: {TABLE8_OUTPUT}")
    return TABLE8_OUTPUT


def normal_cdf(z: float) -> float:
    """Normal cumulative distribution function"""
    return 0.5 * (1.0 + erf(z / sqrt(2.0)))


def diff_p_value(mean_full: float, std_full: float, n_full: int,
                 mean_sel: float, std_sel: float, n_sel: int) -> float:
    """Approximate two-sample z-test"""
    if n_full <= 1 or n_sel <= 1:
        return np.nan
    se = np.sqrt((std_full ** 2) / n_full + (std_sel ** 2) / n_sel)
    if se == 0:
        return np.nan
    z = (mean_full - mean_sel) / se
    p_two = 2.0 * (1.0 - normal_cdf(abs(z)))
    return float(p_two)


def create_heatmap_data(table8_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Create data matrices for heatmap"""
    
    # Remove summary row
    data_df = table8_df[table8_df['Station'] != 'Summary'].copy()
    
    # Create improvement matrix
    improve_mat = np.full((len(STATIONS), len(GAPS)), np.nan, dtype=float)
    pmat = np.full_like(improve_mat, np.nan, dtype=float)
    
    for i, station in enumerate(STATIONS):
        for j, gap in enumerate(GAPS):
            row = data_df[(data_df['Station'] == station) & (data_df['Gap Length (hours)'] == gap)]
            if row.empty:
                continue
            
            improvement = row.iloc[0]['Improvement (%)']
            superior_strategy = row.iloc[0]['Superior Strategy']
            
            # Set sign based on superior strategy
            if superior_strategy == 'Full':
                improve_mat[i, j] = improvement
            else:
                improve_mat[i, j] = -improvement
    
    return improve_mat, pmat


def plot_heatmap(improve_mat: np.ndarray, pmat: np.ndarray) -> Path:
    """Create and save heatmap"""
    
    fig, ax = plt.subplots(figsize=(10, 4.5))
    
    # Diverging colormap centered at 0
    vlim = np.nanmax(np.abs(improve_mat))
    vlim = 5.0 if not np.isfinite(vlim) or vlim == 0 else float(min(max(vlim, 5.0), 70.0))
    im = ax.imshow(improve_mat, cmap='RdBu_r', vmin=-vlim, vmax=vlim, aspect='auto')

    # Ticks and labels
    ax.set_yticks(range(len(STATIONS)))
    ax.set_yticklabels(STATIONS)
    ax.set_xticks(range(len(GAPS)))
    ax.set_xticklabels([str(g) for g in GAPS])
    ax.set_xlabel('Gap length (hours)')
    ax.set_ylabel('Station')

    # Cell value annotations
    for i in range(len(STATIONS)):
        for j in range(len(GAPS)):
            val = improve_mat[i, j]
            if np.isfinite(val):
                color = 'white' if abs(val) > (0.5 * vlim) else 'black'
                ax.text(j, i, f"{val:.1f}", ha='center', va='center', fontsize=9, color=color)

    # Colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Improvement of Full over Selective (%)\n(positive = Full better, negative = Selective better)')

    FIGURE6_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIGURE6_OUTPUT, dpi=600, bbox_inches='tight')
    plt.close(fig)
    
    print(f"✅ Figure 6 saved: {FIGURE6_OUTPUT}")
    return FIGURE6_OUTPUT


def parse_mae_with_std(mae_str: str) -> Tuple[float, float]:
    """Parse MAE value and std from string format like '5.63 ± 0.95'"""
    if pd.isna(mae_str):
        return np.nan, np.nan
    
    s = str(mae_str)
    if '±' in s:
        parts = s.split('±')
        try:
            mean_val = float(parts[0].strip())
            std_val = float(parts[1].strip())
            return mean_val, std_val
        except (ValueError, IndexError):
            return np.nan, np.nan
    else:
        try:
            mean_val = float(s)
            return mean_val, np.nan
        except ValueError:
            return np.nan, np.nan


def create_figure7_data(full_df: pd.DataFrame, sel_df: pd.DataFrame) -> pd.DataFrame:
    """Create data for Figure 7: MAE vs gap length dependency"""
    
    figure7_data = []
    
    for station in STATIONS:
        for gap in GAPS:
            # Get full compression data
            full_row = full_df[(full_df['Station'] == station) & (full_df['Gap_Length'] == gap)]
            sel_row = sel_df[(sel_df['Station'] == station) & (sel_df['Gap_Length'] == gap)]
            
            if not full_row.empty:
                full_mae, full_std = parse_mae_with_std(full_row.iloc[0]['DynamicSeq2SeqXGB_MAE'])
                if not pd.isna(full_mae):
                    figure7_data.append({
                        'Station': station,
                        'Gap_Length': gap,
                        'MAE_Mean': full_mae,
                        'MAE_Std': full_std if not pd.isna(full_std) else 0.0,
                        'Strategy': 'Full'
                    })
            
            if not sel_row.empty:
                sel_mae, sel_std = parse_mae_with_std(sel_row.iloc[0]['DynamicSeq2SeqXGB_MAE'])
                if not pd.isna(sel_mae):
                    figure7_data.append({
                        'Station': station,
                        'Gap_Length': gap,
                        'MAE_Mean': sel_mae,
                        'MAE_Std': sel_std if not pd.isna(sel_std) else 0.0,
                        'Strategy': 'Selective'
                    })
    
    return pd.DataFrame(figure7_data)


def plot_figure7(figure7_df: pd.DataFrame) -> Path:
    """Create and save Figure 7: MAE vs gap length dependency"""
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot individual data points and trend lines
    for strategy in ['Full', 'Selective']:
        strategy_data = figure7_df[figure7_df['Strategy'] == strategy]
        color = 'blue' if strategy == 'Full' else 'red'
        
        # Plot individual points
        ax.scatter(strategy_data['Gap_Length'], strategy_data['MAE_Mean'], 
                  alpha=0.6, s=50, color=color, label=f'{strategy} (individual stations)')
        
        # Calculate and plot trend line
        if not strategy_data.empty:
            # Group by gap length and calculate median for trend
            trend_data = strategy_data.groupby('Gap_Length')['MAE_Mean'].median().reset_index()
            
            # Fit linear trend
            z = np.polyfit(trend_data['Gap_Length'], trend_data['MAE_Mean'], 1)
            p = np.poly1d(z)
            
            # Plot trend line
            ax.plot(trend_data['Gap_Length'], p(trend_data['Gap_Length']), 
                   color=color, linewidth=2, linestyle='--', 
                   label=f'{strategy} (trend)', alpha=0.8)
    
    # Formatting
    ax.set_xlabel('Gap length (hours)', fontsize=12)
    ax.set_ylabel('MAE (μg/m³)', fontsize=12)
    # ax.set_title('Imputation error (MAE) as a function of gap length', fontsize=14)  # Removed title
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper left', frameon=False, fontsize=11)
    
    # Set x-axis ticks to show all gap lengths
    ax.set_xticks([5, 12, 24, 48, 72])
    ax.set_xlim(0, 75)
    
    # Add subtle background for readability
    ax.set_facecolor('#fafafa')
    
    FIGURE7_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(FIGURE7_OUTPUT, dpi=600, bbox_inches='tight')
    plt.close(fig)
    
    print(f"✅ Figure 7 saved: {FIGURE7_OUTPUT}")
    return FIGURE7_OUTPUT


def load_scatter_data(station: str, gap_length: int, data_source_dir: Optional[Path] = None) -> Optional[pd.DataFrame]:
    """Load scatter data for a specific station and gap length."""
    if data_source_dir is None:
        # Default to enhanced scatter plots directory
        project_root = Path(__file__).parent.parent.parent.parent
        data_source_dir = project_root / "scatter_plots_enhanced" / "PLOTS_enhanced" / "plots_corrected_multi"
    
    data_file = data_source_dir / station / f"scatter_data_gap_{gap_length}.csv"
    
    if data_file.exists():
        try:
            data = pd.read_csv(data_file)
            print(f"✅ Loaded {len(data)} points for {station} (gap {gap_length}h)")
            return data
        except Exception as e:
            print(f"❌ Error loading {data_file}: {e}")
            return None
    else:
        print(f"⚠️  Data file not found: {data_file}")
        return None


def create_figure_s3_scatter_plot(data_source_dir: Optional[Path] = None) -> Optional[Path]:
    """Create Figure S3: Multi-station scatter plot comparison."""
    print("\n🎨 Creating Figure S3: Multi-station scatter plot...")
    
    # Create output directory
    FIGURES3_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    # Remove the last subplot (we only have 5 stations)
    fig.delaxes(axes[5])
    
    station_items = list(ALL_STATIONS.items())
    
    for i, (station_id, station_name) in enumerate(station_items):
        ax = axes[i]
        
        all_data = []
        
        # Load data for all gap lengths
        for gap_length in GAPS:
            data = load_scatter_data(station_id, gap_length, data_source_dir)
            if data is not None:
                data['gap_length'] = gap_length
                all_data.append(data)
        
        if not all_data:
            print(f"No data found for {station_name}")
            # Create placeholder
            ax.text(0.5, 0.5, f'No data\navailable\nfor {station_name}', 
                   ha='center', va='center', transform=ax.transAxes,
                   fontsize=12, bbox=dict(boxstyle="round,pad=0.3", facecolor='lightgray'))
            ax.set_title(f'{station_name}', fontsize=12, fontweight='bold')
            continue
        
        # Combine all data
        combined_data = pd.concat(all_data, ignore_index=True)
        
        # Create scatter plot with color coding
        for gap_length in GAPS:
            gap_data = combined_data[combined_data['gap_length'] == gap_length]
            if not gap_data.empty:
                ax.scatter(gap_data['true_values'], gap_data['predicted_values'], 
                          alpha=0.6, s=15, c=SCATTER_COLOR_MAP[gap_length], 
                          label=f'{gap_length}h', edgecolors='none')
        
        # Add perfect prediction line (1:1)
        if len(combined_data) > 0:
            min_val = combined_data[['true_values', 'predicted_values']].min().min()
            max_val = combined_data[['true_values', 'predicted_values']].max().max()
            ax.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.8, linewidth=1.5)
        
        # Customize subplot for academic publication
        ax.set_xlabel('Actual (μg/m³)', fontsize=10)
        ax.set_ylabel('Predicted (μg/m³)', fontsize=10)
        ax.set_title(f'{station_name}', fontsize=12, fontweight='bold')
        
        # Add legend only to the last subplot (5th station) in lower right corner to avoid clutter
        if i == 4:  # 5th station (0-indexed)
            ax.legend(fontsize=8, loc='lower right', framealpha=0.9, title='Gap Length')
        
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal', adjustable='box')
        
        # Calculate and display metrics
        try:
            from sklearn.metrics import r2_score, mean_absolute_error
            if len(combined_data) > 0:
                r2 = r2_score(combined_data['true_values'], combined_data['predicted_values'])
                mae = mean_absolute_error(combined_data['true_values'], combined_data['predicted_values'])
                
                # Add metrics text box
                metrics_text = f'R² = {r2:.3f}\nMAE = {mae:.1f}'
                ax.text(0.05, 0.95, metrics_text, transform=ax.transAxes, fontsize=9,
                       verticalalignment='top', bbox=dict(boxstyle='round,pad=0.3', 
                       facecolor='white', alpha=0.8))
        except ImportError:
            print("⚠️  sklearn not available for metrics calculation")
    
    # No overall title (as requested)
    plt.tight_layout()
    
    # Save combined figure
    plt.savefig(FIGURES3_OUTPUT, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"✅ Figure S3 saved: {FIGURES3_OUTPUT}")
    return FIGURES3_OUTPUT


def main() -> bool:
    """Main function"""
    print("🔧 Creating compression strategy comparison...")
    
    try:
        # Load data
        full_df, sel_df = load_compression_results()
        
        # Create Table 8
        table8_df = create_table8(full_df, sel_df)
        save_table8(table8_df)
        
        # Create heatmap
        improve_mat, pmat = create_heatmap_data(table8_df)
        plot_heatmap(improve_mat, pmat)
        
        # Create Figure 7
        figure7_df = create_figure7_data(full_df, sel_df)
        plot_figure7(figure7_df)
        
        # Create Figure S3 (scatter plots)
        try:
            create_figure_s3_scatter_plot()
        except Exception as e:
            print(f"⚠️  Could not create Figure S3: {e}")
            print("   This is optional and does not affect other results.")
        
        # Print summary
        data_df = table8_df[table8_df['Station'] != 'Summary']
        full_wins = (data_df['Superior Strategy'] == 'Full').sum()
        sel_wins = (data_df['Superior Strategy'] == 'Selective').sum()
        total = len(data_df)
        
        print(f"\n📊 Summary:")
        print(f"   Total comparisons: {total}")
        print(f"   Full wins: {full_wins} ({full_wins/total*100:.1f}%)")
        print(f"   Selective wins: {sel_wins} ({sel_wins/total*100:.1f}%)")
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


if __name__ == '__main__':
    success = main()
    if not success:
        raise SystemExit(1)
