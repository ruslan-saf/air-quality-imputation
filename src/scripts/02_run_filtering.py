#!/usr/bin/env python3
"""
Script for selective compression filtering based on data completeness criteria.
Adapted from run_data_filtering.py

This script:
1. Loads hourly data from df_hourly_merged.xlsx
2. Applies 70% completeness threshold filtering
3. Requires 24+ consecutive valid hours
4. Requires minimum 3 months above 70% completeness threshold
5. Saves filtered data as df_hourly_selective_70.xlsx
6. Generates completeness reports and visualizations

Usage: python 02_run_filtering.py
"""

import pandas as pd
import numpy as np
from pathlib import Path
import sys
import os

# Add modules path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'modules'))

from data_filtering_module import (
    calculate_station_completeness,
    filter_data_by_completeness,
    apply_multiple_thresholds
)

def setup_environment():
    """Setup environment and station mapping"""
    station_mapping = {
        '16098828': 'app_center',
        '16101230': 'app_2pavlodar', 
        '16101231': 'app_pspu',
        '16101232': 'app_metallurg',
        '16101233': 'app_zaton'
    }
    return station_mapping

def load_data():
    """Load data from hourly merged file"""
    print("📂 Loading data...")
    try:
        data_path = Path('data/df_hourly_merged.xlsx')
        if not data_path.exists():
            print(f"❌ File not found: {data_path}")
            print("   Please run data preparation first: python 01_prepare_data.py")
            return None
        
        df_hourly = pd.read_excel(data_path)
        df_hourly['date'] = pd.to_datetime(df_hourly['date'])
        print(f"✅ Loaded {len(df_hourly):,} records")
        print(f"   Period: {df_hourly['date'].min()} - {df_hourly['date'].max()}")
        return df_hourly
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return None

def analyze_original_completeness(df_hourly, station_mapping):
    """Analyze initial data completeness"""
    print("\n📊 Analyzing initial data completeness...")
    completeness_stats = calculate_station_completeness(df_hourly, station_mapping)
    
    print("\nINITIAL COMPLETENESS BY STATION:")
    print("-" * 50)
    for _, row in completeness_stats.iterrows():
        missing_pct = 100 - row['completeness_pct']
        print(f"{row['station_name']:<15}: {row['completeness_pct']:>5.1f}% complete ({missing_pct:>5.1f}% missing)")
    
    return completeness_stats

def test_filtering_thresholds(df_hourly, station_mapping):
    """Test different completeness thresholds (for console output only)"""
    print("\n🔍 Testing different completeness thresholds...")
    thresholds = [60, 70, 80, 90]
    results = apply_multiple_thresholds(df_hourly, thresholds, station_mapping)

    print("\nFILTERING RESULTS:")
    print("-" * 60)
    print(f"{'Threshold':<8} {'Hours':<10} {'Stations':<10} {'Avg Complete':<15}")
    print("-" * 60)

    for threshold, result in results.items():
        if result['total_hours'] > 0:
            completeness_values = [
                stats['completeness_pct']
                for stats in result['stats']['filtered_stats'].values()
                if stats['total_hours'] > 0
            ]
            avg_completeness = np.mean(completeness_values) if completeness_values else 0
        else:
            avg_completeness = 0

        print(f"{threshold}%    {result['total_hours']:<10} {result['stations_with_data']:<10} {avg_completeness:<15.1f}")

    return results

def apply_main_filtering(df_hourly, station_mapping):
    """Apply main filtering with 70% threshold and minimum 3 months requirement"""
    print("\n🎯 Applying main filtering (70% threshold, min 3 months above threshold)...")
    df_filtered, stats = filter_data_by_completeness(
        df_hourly, 
        completeness_threshold=70.0,
        min_consecutive_hours=24,
        min_months_above_threshold=3,
        station_mapping=station_mapping
    )
    
    reduction_pct = (len(df_hourly) - len(df_filtered)) / len(df_hourly) * 100
    print(f"✅ Filtering completed:")
    print(f"   Original: {len(df_hourly):,} hours")
    print(f"   After filtering: {len(df_filtered):,} hours")
    print(f"   Removed: {reduction_pct:.1f}% of data")
    
    return df_filtered, stats

def create_compression_impact_table(df_hourly, df_filtered, station_mapping, original_stats, filtered_stats):
    """Create Table 4: Compression Impact Analysis"""
    print("\n📊 Creating Table 4: Compression Impact Analysis...")

    data = []
    for app_id, station_name in station_mapping.items():
        if station_name in original_stats and station_name in filtered_stats:
            orig = original_stats[station_name]
            filt = filtered_stats[station_name]

            # Calculate valid months after all filtering stages
            # Valid months = months that passed all three levels of filtering
            station_filtered_data = df_filtered[df_filtered['app_id'] == int(app_id)]
            
            if len(station_filtered_data) > 0:
                # Count months in filtered data (months that passed all filters)
                station_filtered_data_copy = station_filtered_data.copy()
                station_filtered_data_copy['month_year'] = station_filtered_data_copy['date'].dt.to_period('M')
                valid_months = len(station_filtered_data_copy['month_year'].unique())
            else:
                valid_months = 0
            
            # Get total months from original data
            station_data_orig = df_hourly[df_hourly['app_id'] == int(app_id)].copy()
            station_data_orig['month_year'] = station_data_orig['date'].dt.to_period('M')
            total_months = len(station_data_orig['month_year'].unique())
            
            valid_months_ratio = f"{valid_months}/{total_months}"

            # Calculate actual completeness for selective compression
            # If no data remains after filtering, completeness should be 0.0
            if filt['total_hours'] == 0:
                selective_completeness = 0.0
            else:
                # Calculate completeness for the station in filtered dataset
                station_filtered_data = df_filtered[df_filtered['app_id'] == int(app_id)]
                if len(station_filtered_data) > 0:
                    valid_pm25 = station_filtered_data['pm25_hourly'].notna().sum()
                    selective_completeness = (valid_pm25 / len(station_filtered_data)) * 100
                else:
                    selective_completeness = 0.0

            data.append({
                'Station': station_name,
                'Original completeness (%)': round(orig['completeness_pct'], 1),
                'After selective compression (%)': round(selective_completeness, 1),
                'After full compression (%)': 100.0,
                'Valid Months': valid_months_ratio
            })

    if data:
        df_table4 = pd.DataFrame(data)
        output_path = 'outputs/tables/table4_compression_impact.xlsx'
        Path(output_path).parent.mkdir(exist_ok=True, parents=True)
        df_table4.to_excel(output_path, index=False)
        print(f"✅ Table 4 saved: {output_path}")
        return df_table4
    return None

def create_data_quality_table(df_hourly, df_filtered, station_mapping, original_stats, filtered_stats):
    """Create Table 5: Data Quality Characteristics and Compression Strategy Outcomes"""
    print("\n📊 Creating Table 5: Data Quality Characteristics and Compression Strategy Outcomes...")

    data = []
    for app_id, station_name in station_mapping.items():
        if station_name in original_stats and station_name in filtered_stats:
            orig = original_stats[station_name]
            filt = filtered_stats[station_name]

            # === ORIGINAL DATA STATISTICS (before filtering) ===
            station_data_orig = df_hourly[df_hourly['app_id'] == int(app_id)].copy()
            station_data_orig = station_data_orig.sort_values('date')

            # Original gap statistics
            missing_mask_orig = station_data_orig['pm25_hourly'].isna()
            gap_lengths_orig = []
            current_gap = 0
            
            for is_missing in missing_mask_orig:
                if is_missing:
                    current_gap += 1
                else:
                    if current_gap > 0:
                        gap_lengths_orig.append(current_gap)
                        current_gap = 0
            
            if current_gap > 0:
                gap_lengths_orig.append(current_gap)

            if len(gap_lengths_orig) > 0:
                orig_mean_gap = np.mean(gap_lengths_orig)
                orig_max_gap = np.max(gap_lengths_orig)
            else:
                orig_mean_gap = orig_max_gap = 0

            # Original PM2.5 statistics
            pm25_values_orig = station_data_orig['pm25_hourly'].dropna()
            orig_mean_pm25 = pm25_values_orig.mean() if len(pm25_values_orig) > 0 else 0
            orig_max_pm25 = pm25_values_orig.max() if len(pm25_values_orig) > 0 else 0

            # === FILTERED DATA STATISTICS (after selective compression) ===
            station_data_filt = df_filtered[df_filtered['app_id'] == int(app_id)].copy()
            
            # Initialize filtered gap statistics
            gap_lengths_filt = []
            filt_mean_gap = filt_max_gap = 0
            filt_mean_pm25 = filt_max_pm25 = 0
            
            if len(station_data_filt) > 0:
                station_data_filt = station_data_filt.sort_values('date')
                
                # Filtered gap statistics
                missing_mask_filt = station_data_filt['pm25_hourly'].isna()
                current_gap = 0
                
                for is_missing in missing_mask_filt:
                    if is_missing:
                        current_gap += 1
                    else:
                        if current_gap > 0:
                            gap_lengths_filt.append(current_gap)
                            current_gap = 0
                
                if current_gap > 0:
                    gap_lengths_filt.append(current_gap)

                if len(gap_lengths_filt) > 0:
                    filt_mean_gap = np.mean(gap_lengths_filt)
                    filt_max_gap = np.max(gap_lengths_filt)

                # Filtered PM2.5 statistics
                pm25_values_filt = station_data_filt['pm25_hourly'].dropna()
                filt_mean_pm25 = pm25_values_filt.mean() if len(pm25_values_filt) > 0 else 0
                filt_max_pm25 = pm25_values_filt.max() if len(pm25_values_filt) > 0 else 0

            # Compression ratio
            selective_ratio = filt['total_hours'] / orig['total_hours'] if orig['total_hours'] > 0 else 0

            data.append({
                'Station': station_name,
                # Original data characteristics
                'Original Completeness (%)': round(orig['completeness_pct'], 1),
                'Original Gaps Number': len(gap_lengths_orig),
                'Original Mean Gap (hours)': round(orig_mean_gap, 1),
                'Original Max Gap (hours)': round(orig_max_gap, 1),
                'Original Mean PM₂.₅ (μg/m³)': round(orig_mean_pm25, 1),
                'Original Max PM₂.₅ (μg/m³)': round(orig_max_pm25, 1),
                # Filtered data characteristics
                'Filtered Completeness (%)': round(filt['completeness_pct'], 1),
                'Filtered Gaps Number': len(gap_lengths_filt),
                'Filtered Mean Gap (hours)': round(filt_mean_gap, 1),
                'Filtered Max Gap (hours)': round(filt_max_gap, 1),
                'Filtered Mean PM₂.₅ (μg/m³)': round(filt_mean_pm25, 1),
                'Filtered Max PM₂.₅ (μg/m³)': round(filt_max_pm25, 1),
                # Compression ratio
                'Selective Compression Ratio': round(selective_ratio, 3)
            })

    if data:
        df_table5 = pd.DataFrame(data)
        
        # Transpose the table: stations as columns, parameters as rows
        df_table5_transposed = df_table5.set_index('Station').T
        
        # Reset index to make parameters a regular column
        df_table5_transposed = df_table5_transposed.reset_index()
        df_table5_transposed = df_table5_transposed.rename(columns={'index': 'Parameter'})
        
        output_path = 'outputs/tables/table5_data_quality_characteristics_and_compression_strategy_outcomes.xlsx'
        Path(output_path).parent.mkdir(exist_ok=True, parents=True)
        df_table5_transposed.to_excel(output_path, index=False)
        print(f"✅ Table 5 (transposed) saved: {output_path}")
        return df_table5_transposed
    return None

def create_reports_and_plots(stats, results, df_hourly, df_filtered, station_mapping):
    """Create tables and console reports"""
    print("\n📋 Creating tables and reports...")

    # Create Table 4
    table4 = create_compression_impact_table(df_hourly, df_filtered, station_mapping,
                                           stats['original_stats'], stats['filtered_stats'])

    # Create Table 5
    table5 = create_data_quality_table(df_hourly, df_filtered, station_mapping,
                                     stats['original_stats'], stats['filtered_stats'])

    return table4, table5

def save_filtered_data(df_filtered, results):
    """Save main selective compression file (per technical plan)"""
    print("\n💾 Saving filtered data...")

    # Selective compression file (70% completeness threshold) - only required output
    filtered_path = 'data/df_hourly_selective_70.xlsx'
    df_filtered.to_excel(filtered_path, index=False)
    print(f"✅ Selective compression file: {filtered_path}")
    print("   (Only required output per technical plan - no additional threshold files created)")

def print_station_statistics(stats, station_mapping):
    """Print detailed station statistics"""
    print("\n📈 DETAILED STATION STATISTICS (after 70% filtering):")
    print("-" * 70)
    print(f"{'Station':<15} {'Was Hours':<12} {'Now Hours':<12} {'Was %':<8} {'Now %':<8}")
    print("-" * 70)
    
    for station_name in station_mapping.values():
        if station_name in stats['original_stats'] and station_name in stats['filtered_stats']:
            orig = stats['original_stats'][station_name]
            filt = stats['filtered_stats'][station_name]
            
            print(f"{station_name:<15} {orig['total_hours']:<12} {filt['total_hours']:<12} "
                  f"{orig['completeness_pct']:<8.1f} {filt['completeness_pct']:<8.1f}")

def main():
    """Main function"""
    print("🔄 STARTING SELECTIVE COMPRESSION FILTERING")
    print("=" * 60)
    
    # Setup environment
    station_mapping = setup_environment()
    
    # Load data
    df_hourly = load_data()
    if df_hourly is None:
        return False
    
    # Analyze initial completeness
    analyze_original_completeness(df_hourly, station_mapping)
    
    # Test thresholds (console output only)
    results = test_filtering_thresholds(df_hourly, station_mapping)

    # Main filtering
    df_filtered, stats = apply_main_filtering(df_hourly, station_mapping)

    # Create tables
    table4, table5 = create_reports_and_plots(stats, results, df_hourly, df_filtered, station_mapping)

    # Save data (only required output)
    save_filtered_data(df_filtered, results)

    # Station statistics
    print_station_statistics(stats, station_mapping)

    # Conclusion
    print("\n🎉 SELECTIVE COMPRESSION FILTERING COMPLETED!")
    print("=" * 50)
    print("✅ Created files:")
    print("   - data/df_hourly_selective_70.xlsx (main selective compression dataset)")
    print("   - outputs/tables/table4_compression_impact.xlsx (compression impact analysis)")
    print("   - outputs/tables/table5_data_quality_characteristics_and_compression_strategy_outcomes.xlsx (detailed analysis)")
    print()
    print("📋 Filtering criteria applied:")
    print("   - 70% completeness threshold per month")
    print("   - Minimum 24 consecutive valid hours")
    print("   - Minimum 3 months above 70% threshold")
    print()

    return True

if __name__ == "__main__":
    success = main()
    if not success:
        exit(1)