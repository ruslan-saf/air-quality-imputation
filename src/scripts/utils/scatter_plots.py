#!/usr/bin/env python3
"""
Enhanced Scatter Plots Generator
Creates combined scatter plots with color coding by gap length for each station.

Output:
- 5 panels (one per station)
- Each panel shows one scatter plot with 5 colored groups (gap lengths 5, 12, 24, 48, 72h)
- Color scheme: blue (5h), green (12h), yellow (24h), orange (48h), red (72h)
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Configuration
STATIONS = ['app_center', 'app_2pavlodar', 'app_pspu', 'app_metallurg', 'app_zaton']
GAP_LENGTHS = [5, 12, 24, 48, 72]
COLORS = ['blue', 'green', 'yellow', 'orange', 'red']
COLOR_MAP = dict(zip(GAP_LENGTHS, COLORS))

# Paths
PLOTS_DIR = Path('outputs/figures/supplementary')
PLOTS_DIR.mkdir(exist_ok=True)

def load_scatter_data(station, gap_length):
    """Load scatter data for a specific station and gap length"""
    # Expect CSVs saved by summarize_results under station-specific output_dir
    # Try both full and selective default locations
    candidates = [
        Path(f"outputs/figures/supplementary/{station}/scatter_data_gap_{gap_length}.csv"),
        Path(f"outputs/figures/supplementary/{station}_filtered/scatter_data_gap_{gap_length}.csv"),
    ]
    for p in candidates:
        if p.exists():
            return pd.read_csv(p)
    if os.path.exists(data_file):
        return pd.read_csv(data_file)
    else:
        print(f"Warning: scatter data for gap={gap_length} not found for {station}")
        return None

def create_station_scatter_plot(station):
    """Create combined scatter plot for one station with color coding by gap length"""
    print(f"Creating scatter plot for {station}...")
    
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    
    all_data = []
    
    # Load data for all gap lengths
    for gap_length in GAP_LENGTHS:
        data = load_scatter_data(station, gap_length)
        if data is not None:
            data['gap_length'] = gap_length
            all_data.append(data)
    
    if not all_data:
        print(f"No data found for {station}")
        return
    
    # Combine all data
    combined_data = pd.concat(all_data, ignore_index=True)
    
    # Create scatter plot with color coding
    for gap_length in GAP_LENGTHS:
        gap_data = combined_data[combined_data['gap_length'] == gap_length]
        if not gap_data.empty:
            ax.scatter(gap_data['true_values'], gap_data['predicted_values'], 
                      alpha=0.6, s=20, c=COLOR_MAP[gap_length], 
                      label=f'{gap_length}h gap')
    
    # Add diagonal line
    min_val = combined_data[['true_values', 'predicted_values']].min().min()
    max_val = combined_data[['true_values', 'predicted_values']].max().max()
    ax.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.7, linewidth=2)
    
    # Customize plot
    ax.set_xlabel('True PM₂.₅ (µg/m³)', fontsize=12)
    ax.set_ylabel('Predicted PM₂.₅ (µg/m³)', fontsize=12)
    ax.set_title(f'{station.replace("_", " ").title()}: True vs Predicted', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10, loc='upper left')
    ax.grid(True, alpha=0.3)
    
    # Set equal aspect ratio
    ax.set_aspect('equal', adjustable='box')
    
    # Save plot
    output_file = PLOTS_DIR / f"scatter_combined_{station}.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {output_file}")

def create_all_stations_figure():
    """Create a single figure with all 5 stations as subplots"""
    print("Creating combined figure with all stations...")
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    # Remove the last subplot (we only have 5 stations)
    fig.delaxes(axes[5])
    
    for i, station in enumerate(STATIONS):
        ax = axes[i]
        
        all_data = []
        
        # Load data for all gap lengths
        for gap_length in GAP_LENGTHS:
            data = load_scatter_data(station, gap_length)
            if data is not None:
                data['gap_length'] = gap_length
                all_data.append(data)
        
        if not all_data:
            print(f"No data found for {station}")
            continue
        
        # Combine all data
        combined_data = pd.concat(all_data, ignore_index=True)
        
        # Create scatter plot with color coding
        for gap_length in GAP_LENGTHS:
            gap_data = combined_data[combined_data['gap_length'] == gap_length]
            if not gap_data.empty:
                ax.scatter(gap_data['true_values'], gap_data['predicted_values'], 
                          alpha=0.6, s=15, c=COLOR_MAP[gap_length], 
                          label=f'{gap_length}h')
        
        # Add diagonal line
        min_val = combined_data[['true_values', 'predicted_values']].min().min()
        max_val = combined_data[['true_values', 'predicted_values']].max().max()
        ax.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.7, linewidth=1.5)
        
        # Customize subplot
        ax.set_xlabel('True (µg/m³)', fontsize=10)
        ax.set_ylabel('Predicted (µg/m³)', fontsize=10)
        ax.set_title(f'{station.replace("_", " ").title()}', fontsize=12, fontweight='bold')
        ax.legend(fontsize=8, loc='upper left')
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal', adjustable='box')
    
    # Add overall title
    fig.suptitle('True vs Predicted PM₂.₅ Concentrations by Station\n(DynamicSeq2SeqXGB Model - Full Compression)', 
                 fontsize=16, fontweight='bold', y=0.98)
    
    plt.tight_layout()
    
    # Save combined figure
    output_file = PLOTS_DIR / "scatter_all_stations_combined.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved combined figure: {output_file}")

def main():
    """Main function"""
    print("Enhanced Scatter Plots Generator")
    print("=" * 50)
    
    # Create individual station plots
    for station in STATIONS:
        create_station_scatter_plot(station)
    
    # Create combined figure
    create_all_stations_figure()
    
    print("\nAll scatter plots created successfully!")
    print(f"Results saved in: {PLOTS_DIR}")

if __name__ == "__main__":
    main()

