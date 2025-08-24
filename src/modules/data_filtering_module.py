"""
Module for data filtering based on completeness criteria.
Used for analyzing the impact of data quality on time series reconstruction methods.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt

def calculate_station_completeness(df_hourly: pd.DataFrame, 
                                station_mapping: Dict[str, str]) -> pd.DataFrame:
    """
    Calculate data completeness statistics for each station.
    
    Parameters:
    -----------
    df_hourly : pd.DataFrame
        Hourly data for all stations
    station_mapping : Dict[str, str]
        Mapping app_id -> station_name
        
    Returns:
    --------
    pd.DataFrame
        Completeness statistics by station
    """
    stats = []
    
    for app_id, station_name in station_mapping.items():
        station_data = df_hourly[df_hourly['app_id'] == int(app_id)].copy()
        
        if station_data.empty:
            continue
            
        total_hours = len(station_data)
        valid_pm25 = station_data['pm25_hourly'].notna().sum()
        completeness_pct = (valid_pm25 / total_hours) * 100
        
        # Monthly statistics
        station_data['month_year'] = station_data['date'].dt.to_period('M')
        monthly_stats = []
        
        for month, month_data in station_data.groupby('month_year'):
            month_total = len(month_data)
            valid_pm25 = month_data['pm25_hourly'].notna().sum()
            month_completeness = (valid_pm25 / month_total) * 100
            monthly_stats.append({
                'month': str(month),
                'completeness': month_completeness
            })
        
        # Find best and worst months
        if monthly_stats:
            best_month = max(monthly_stats, key=lambda x: x['completeness'])
            worst_month = min(monthly_stats, key=lambda x: x['completeness'])
        else:
            best_month = worst_month = {'month': 'N/A', 'completeness': 0}
        
        stats.append({
            'app_id': app_id,
            'station_name': station_name,
            'total_hours': total_hours,
            'valid_hours': valid_pm25,
            'completeness_pct': completeness_pct,
            'best_month': best_month['month'],
            'best_month_completeness': best_month['completeness'],
            'worst_month': worst_month['month'],
            'worst_month_completeness': worst_month['completeness'],
            'monthly_stats': monthly_stats
        })
    
    return pd.DataFrame(stats)

def filter_data_by_completeness(df_hourly: pd.DataFrame,
                              completeness_threshold: float = 70.0,
                              min_consecutive_hours: int = 24,
                              min_months_above_threshold: int = 3,
                              station_mapping: Optional[Dict[str, str]] = None) -> Tuple[pd.DataFrame, Dict]:
    """
    Filter data based on completeness criteria.
    
    Parameters:
    -----------
    df_hourly : pd.DataFrame
        Original hourly data
    completeness_threshold : float
        Minimum completeness percentage to include a month (default 70%)
    min_consecutive_hours : int
        Minimum number of consecutive valid hours required (default 24)
    min_months_above_threshold : int
        Minimum number of months that must exceed the completeness threshold (default 3)
    station_mapping : Dict[str, str], optional
        Station names mapping for reporting
        
    Returns:
    --------
    Tuple[pd.DataFrame, Dict]
        Filtered data and filtering statistics
    """
    if station_mapping is None:
        station_mapping = {
            '16098828': 'app_center',
            '16101230': 'app_2pavlodar', 
            '16101231': 'app_pspu',
            '16101232': 'app_metallurg',
            '16101233': 'app_zaton'
        }
    
    filtered_data = []
    filtering_stats = {
        'original_stats': {},
        'filtered_stats': {},
        'removed_months': {},
        'filtering_summary': {}
    }
    
    for app_id, station_name in station_mapping.items():
        station_data = df_hourly[df_hourly['app_id'] == int(app_id)].copy()
        
        if station_data.empty:
            continue
        
        # Original statistics
        orig_total = len(station_data)
        valid_pm25 = station_data['pm25_hourly'].notna().sum()
        orig_completeness = (valid_pm25 / orig_total) * 100
        
        filtering_stats['original_stats'][station_name] = {
            'total_hours': orig_total,
            'valid_hours': valid_pm25,
            'completeness_pct': orig_completeness
        }
        
        # Group by months
        station_data['month_year'] = station_data['date'].dt.to_period('M')
        filtered_months = []
        removed_months = []
        months_above_threshold = 0
        
        for month, month_data in station_data.groupby('month_year'):
            month_total = len(month_data)
            valid_pm25 = month_data['pm25_hourly'].notna().sum()
            month_completeness = (valid_pm25 / month_total) * 100
            
            if month_completeness >= completeness_threshold:
                months_above_threshold += 1
                # Additional check for consecutive valid hours
                if min_consecutive_hours > 0:
                    valid_sequences = find_consecutive_valid_hours(month_data, min_consecutive_hours)
                    if len(valid_sequences) > 0:
                        filtered_months.append(month_data)
                    else:
                        removed_months.append({
                            'month': str(month),
                            'reason': 'insufficient_consecutive_hours',
                            'completeness': month_completeness,
                            'max_consecutive': max([len(seq) for seq in valid_sequences] + [0])
                        })
                else:
                    filtered_months.append(month_data)
            else:
                removed_months.append({
                    'month': str(month),
                    'reason': 'low_completeness',
                    'completeness': month_completeness,
                    'threshold': completeness_threshold
                })
        
        # Check if station has enough months above threshold
        if months_above_threshold < min_months_above_threshold:
            # Remove all months for this station
            removed_months.extend([
                {
                    'month': str(month),
                    'reason': 'insufficient_months_above_threshold',
                    'completeness': month_completeness,
                    'months_above_threshold': months_above_threshold,
                    'required': min_months_above_threshold
                }
                for month, month_data in station_data.groupby('month_year')
            ])
            filtered_months = []  # Clear all filtered months
        
        # Combine filtered months and verify final completeness
        if filtered_months:
            station_filtered = pd.concat(filtered_months, ignore_index=True)
            station_filtered = station_filtered.drop('month_year', axis=1)
            
            # Calculate final completeness based on valid PM2.5 values
            filt_total = len(station_filtered)
            valid_pm25 = station_filtered['pm25_hourly'].notna().sum()
            filt_completeness = (valid_pm25 / filt_total) * 100
            
            # Only keep data if final completeness meets threshold
            if filt_completeness >= completeness_threshold:
                filtered_data.append(station_filtered)
                filtering_stats['filtered_stats'][station_name] = {
                    'total_hours': filt_total,
                    'valid_hours': valid_pm25,
                    'completeness_pct': filt_completeness,
                    'months_kept': len(filtered_months),
                    'months_removed': len(removed_months)
                }
            else:
                # If final completeness is below threshold, discard all data
                filtering_stats['filtered_stats'][station_name] = {
                    'total_hours': 0,
                    'valid_hours': 0,
                    'completeness_pct': 0.0,
                    'months_kept': 0,
                    'months_removed': len(filtered_months) + len(removed_months)
                }
        else:
            filtering_stats['filtered_stats'][station_name] = {
                'total_hours': 0,
                'valid_hours': 0,
                'completeness_pct': 0.0,
                'months_kept': 0,
                'months_removed': len(removed_months)
            }
        
        filtering_stats['removed_months'][station_name] = removed_months
    
    # Overall filtering statistics
    for station_name in station_mapping.values():
        if station_name in filtering_stats['original_stats'] and station_name in filtering_stats['filtered_stats']:
            orig = filtering_stats['original_stats'][station_name]
            filt = filtering_stats['filtered_stats'][station_name]
            
            hours_reduction = orig['total_hours'] - filt['total_hours']
            hours_reduction_pct = hours_reduction / orig['total_hours'] * 100 if orig['total_hours'] > 0 else 0
            completeness_improvement = filt['completeness_pct'] - orig['completeness_pct']
            
            filtering_stats['filtering_summary'][station_name] = {
                'hours_removed': hours_reduction,
                'hours_reduction_pct': hours_reduction_pct,
                'completeness_improvement': completeness_improvement,
                'filtering_effective': completeness_improvement > 5.0  # Improvement > 5%
            }
    
    # Combine all filtered data
    if filtered_data:
        df_filtered = pd.concat(filtered_data, ignore_index=True)
    else:
        df_filtered = pd.DataFrame()
    
    return df_filtered, filtering_stats

def find_consecutive_valid_hours(df: pd.DataFrame, min_length: int = 24) -> List[List[int]]:
    """
    Find sequences of consecutive valid (non-NaN) hours.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Data to analyze
    min_length : int
        Minimum sequence length
        
    Returns:
    --------
    List[List[int]]
        List of sequences of valid hour indices
    """
    df_sorted = df.sort_values('date').copy()
    valid_mask = ~df_sorted['pm25_hourly'].isna()
    
    sequences = []
    current_sequence = []
    
    for i, is_valid in enumerate(valid_mask):
        if is_valid:
            current_sequence.append(i)
        else:
            if len(current_sequence) >= min_length:
                sequences.append(current_sequence)
            current_sequence = []
    
    # Check last sequence
    if len(current_sequence) >= min_length:
        sequences.append(current_sequence)
    
    return sequences

def create_filtering_report(filtering_stats: Dict, save_path: Optional[str] = None) -> str:
    """
    Create a text report of filtering results.
    
    Parameters:
    -----------
    filtering_stats : Dict
        Filtering statistics
    save_path : str, optional
        Path to save the report
        
    Returns:
    --------
    str
        Report text
    """
    report_lines = []
    report_lines.append("=" * 60)
    report_lines.append("DATA FILTERING REPORT")
    report_lines.append("=" * 60)
    report_lines.append("")
    
    # Station summary table
    report_lines.append("STATION SUMMARY:")
    report_lines.append("-" * 60)
    report_lines.append(f"{'Station':<15} {'Orig%':<8} {'Filt%':<8} {'Removed':<10} {'Improvement':<12}")
    report_lines.append("-" * 60)
    
    for station in filtering_stats['original_stats'].keys():
        orig = filtering_stats['original_stats'][station]
        filt = filtering_stats['filtered_stats'][station]
        summary = filtering_stats['filtering_summary'][station]
        
        report_lines.append(
            f"{station:<15} "
            f"{orig['completeness_pct']:<8.1f} "
            f"{filt['completeness_pct']:<8.1f} "
            f"{summary['hours_reduction_pct']:<10.1f} "
            f"{summary['completeness_improvement']:<12.1f}"
        )
    
    report_lines.append("")
    
    # Station details
    for station in filtering_stats['original_stats'].keys():
        report_lines.append(f"STATION: {station.upper()}")
        report_lines.append("-" * 30)
        
        orig = filtering_stats['original_stats'][station]
        filt = filtering_stats['filtered_stats'][station]
        
        report_lines.append(f"Original: {orig['total_hours']} hours, completeness {orig['completeness_pct']:.1f}%")
        report_lines.append(f"After filtering: {filt['total_hours']} hours, completeness {filt['completeness_pct']:.1f}%")
        report_lines.append(f"Months kept: {filt['months_kept']}, removed: {filt['months_removed']}")
        
        # Removed months
        if filtering_stats['removed_months'][station]:
            report_lines.append("Removed months:")
            for removed in filtering_stats['removed_months'][station]:
                report_lines.append(f"  - {removed['month']}: {removed['reason']} (completeness: {removed['completeness']:.1f}%)")
        
        report_lines.append("")
    
    report_text = "\n".join(report_lines)
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write(report_text)
        print(f"Report saved: {save_path}")
    
    return report_text

def visualize_filtering_impact(original_stats: Dict, filtered_stats: Dict, 
                             save_path: Optional[str] = None, figsize: Tuple[int, int] = (15, 10)):
    """
    Create visualization of filtering impact on data completeness.
    
    Parameters:
    -----------
    original_stats : Dict
        Original statistics by stations
    filtered_stats : Dict
        Statistics after filtering
    save_path : str, optional
        Path to save the plot
    figsize : Tuple[int, int]
        Figure size
    """
    stations = list(original_stats.keys())
    orig_completeness = [original_stats[s]['completeness_pct'] for s in stations]
    filt_completeness = [filtered_stats[s]['completeness_pct'] for s in stations]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    # Plot 1: Completeness comparison before and after
    x = np.arange(len(stations))
    width = 0.35
    
    ax1.bar(x - width/2, orig_completeness, width, label='Original Data', alpha=0.7, color='#2E86AB')
    ax1.bar(x + width/2, filt_completeness, width, label='After Filtering', alpha=0.7, color='#A23B72')
    
    ax1.set_xlabel('Monitoring Stations', fontsize=12)
    ax1.set_ylabel('Data Completeness (%)', fontsize=12)
    ax1.set_title('Impact of Filtering on Data Completeness', fontsize=14, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(stations, rotation=45)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Data volume before and after
    orig_hours = [original_stats[s]['total_hours'] for s in stations]
    filt_hours = [filtered_stats[s]['total_hours'] for s in stations]
    
    ax2.bar(x - width/2, orig_hours, width, label='Original Data', alpha=0.7, color='#2E86AB')
    ax2.bar(x + width/2, filt_hours, width, label='After Filtering', alpha=0.7, color='#A23B72')
    
    ax2.set_xlabel('Monitoring Stations', fontsize=12)
    ax2.set_ylabel('Number of Hours', fontsize=12)
    ax2.set_title('Change in Data Volume', fontsize=14, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(stations, rotation=45)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=600, bbox_inches='tight')
        print(f"Plot saved: {save_path}")
    
    plt.show()

def apply_multiple_thresholds(df_hourly: pd.DataFrame, 
                           thresholds: List[float] = [60, 70, 80, 90],
                           station_mapping: Optional[Dict[str, str]] = None) -> Dict:
    """
    Apply multiple filtering thresholds for comparative analysis.
    
    Parameters:
    -----------
    df_hourly : pd.DataFrame
        Original data
    thresholds : List[float]
        List of completeness thresholds to test
    station_mapping : Dict[str, str], optional
        Station mapping
        
    Returns:
    --------
    Dict
        Filtering results for each threshold
    """
    results = {}
    
    for threshold in thresholds:
        print(f"Applying filtering with {threshold}% threshold...")
        df_filtered, stats = filter_data_by_completeness(
            df_hourly, 
            completeness_threshold=threshold,
            station_mapping=station_mapping
        )
        
        results[threshold] = {
            'filtered_data': df_filtered,
            'stats': stats,
            'total_hours': len(df_filtered),
            'stations_with_data': len([s for s in stats['filtered_stats'].values() if s['total_hours'] > 0])
        }
        
        print(f"  Result: {len(df_filtered)} hours from {results[threshold]['stations_with_data']} stations")
    
    return results

# Example usage
if __name__ == "__main__":
    print("Data filtering module ready for use!")