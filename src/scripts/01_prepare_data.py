#!/usr/bin/env python3
"""
Script for preparing air quality monitoring data and creating Figure 4, Figure S1, and Figure S2.
Converted from an_2-2_data.ipynb

Outputs:
- data/df_hourly_merged.xlsx (main dataset)
- data/df_hourly_filtered.xlsx (filtered dataset)
- outputs/tables/table2_outlier_detection_results.xlsx
- outputs/tables/table3_data_quality_characteristics.xlsx
- outputs/figures/figure4_temporal_completeness_and_gap_ecdf.png
- outputs/figures/supplementary/figure_s1_completeness_summary.png
- outputs/figures/supplementary/figure_s2_*_hourly_completeness.png (5 files)

Usage: python 01_prepare_data.py
"""

import os
import sqlite3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from pathlib import Path
import warnings
from sklearn.preprocessing import StandardScaler

# Suppress warnings
warnings.filterwarnings('ignore')

def setup_environment():
    """Setup environment and create directories"""
    print("🔧 ENVIRONMENT SETUP")
    print("-" * 40)
    
    # Station code mapping
    station_mapping = {
        '16098828': 'app_center',
        '16101230': 'app_2pavlodar',
        '16101231': 'app_pspu',
        '16101232': 'app_metallurg',
        '16101233': 'app_zaton'
    }
    
    # Paths to directories
    # IMPORTANT: Please specify your path to the air_quality_data.sqlite database
    # This database is not included in the repository due to its large size
    DB_PATH = r'C:\Users\ruslan\Documents\GitHub\air_mon_get\air_quality_data.sqlite'  # Change this path!
    DATA_DIR = Path('data')
    OUTPUTS_DIR = Path('outputs')
    TABLES_DIR = OUTPUTS_DIR / 'tables'
    FIGURES_DIR = OUTPUTS_DIR / 'figures'
    
    # Create necessary directories according to clean room structure
    directories = [DATA_DIR, OUTPUTS_DIR, TABLES_DIR, FIGURES_DIR]
    for directory in directories:
        directory.mkdir(exist_ok=True, parents=True)
        print(f"✅ Created/found directory: {directory}")
    
    return station_mapping, DB_PATH

def prepare_station_data(df, station_name, tz='Asia/Tashkent', current=True):
    """Prepare station data: date conversion, filtering, time localization."""
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    df['day'] = df['date'].dt.day
    df['hour'] = df['date'].dt.hour
    df['minute'] = df['date'].dt.minute
    # Note: station_mapping should be passed as parameter, but keeping for compatibility
    station_data = df[df['station_name'] == station_name]
    
    first_record_date = station_data['date'].min()
    if first_record_date.tz is None:
        first_record_date = first_record_date.tz_localize(tz)
    last_record_date = station_data['date'].max()
    if last_record_date.tz is None:
        last_record_date = last_record_date.tz_localize(tz)
    
    if current:
        analysis_end = pd.Timestamp.now(tz=tz).floor('min')
        if analysis_end > last_record_date:
            last_record_date = analysis_end
    return station_data, first_record_date, last_record_date

def get_months_ordered(first_record_date, last_record_date):
    """Generate list of months from first to last record."""
    end_for_range = (last_record_date + pd.offsets.MonthBegin()).replace(day=1)
    months_range = pd.date_range(start=first_record_date.replace(day=1),
                                 end=end_for_range, freq='MS').to_pydatetime().tolist()
    if months_range[-1] > last_record_date:
        months_range = months_range[:-1]
    if first_record_date.day != 1:
        months_range[0] = first_record_date
    return months_range

def load_data(DB_PATH, station_mapping):
    """Load data from SQLite database."""
    print("\n📂 LOADING DATA FROM DATABASE")
    print("-" * 40)
    
    START_DATE = '2024-05-23 00:00:00'
    END_DATE = '2025-07-19 23:59:59'
    
    ids_sql = ','.join(station_mapping.keys())
    query = f"""
    SELECT app_id, date, air_temperature, air_humidity, pm2_5
    FROM air_quality
    WHERE app_id IN ({ids_sql})
      AND date BETWEEN '{START_DATE}' AND '{END_DATE}'
    ORDER BY date
    """
    
    try:
        with sqlite3.connect(DB_PATH) as conn:
            df = pd.read_sql_query(query, conn)
        df['date'] = pd.to_datetime(df['date']).dt.floor('min')
        print(f"✅ Loaded {len(df)} records from database")
        return df
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return None

def flag_outliers(df_in, sensor_max=1000):
    """Primary cleaning of minute-level PM2.5 data (basic rules)."""
    print("\n🧹 PRIMARY CLEANING (MINUTE-LEVEL DATA)")
    print("-" * 50)
    
    df = df_in.copy()
    df.rename(columns={'pm2_5': 'pm25'}, inplace=True)
    df['pm25_raw'] = df['pm25']
    df['pm25_flag'] = 0
    
    # Statistics collection for Table 2
    primary_stats = {}
    
    # 1. Remove duplicates (timestamp, station_id) - FIRST STEP
    initial_count = len(df)
    df = df.drop_duplicates(subset=['date', 'app_id'], keep='first')
    duplicates_removed = initial_count - len(df)
    if duplicates_removed > 0:
        print(f"⚠️ Removed {duplicates_removed} duplicates (same timestamp + station_id)")
    else:
        print("✅ No duplicates found")
    
    # 2. Remove negative or zero values
    bad_phys = (df['pm25'] <= 0)
    df.loc[bad_phys, 'pm25_flag'] = 1
    negative_zero_count = bad_phys.sum()
    print(f"✅ Removed {negative_zero_count} negative/zero values")
    
    # 3. Physically impossible values (> sensor_max)
    impossible_values = df['pm25'] > sensor_max
    df.loc[impossible_values, 'pm25_flag'] = 2
    impossible_count = impossible_values.sum()
    print(f"✅ Removed {impossible_count} physically impossible values (> {sensor_max} µg/m³)")
    
    # Replace outliers with NaN
    df.loc[df['pm25_flag'] > 0, 'pm25'] = np.nan
    
    # Collect statistics by station for Table 2
    for app_id in df['app_id'].unique():
        station_data = df[df['app_id'] == app_id]
        primary_stats[app_id] = {
            'duplicates': duplicates_removed,  # Global count - will be distributed later
            'negative_zero': (station_data['pm25_flag'] == 1).sum(),
            'physical_impossible': (station_data['pm25_flag'] == 2).sum(),
            'total_removed': (station_data['pm25_flag'] > 0).sum()
        }
    
    # Summary of outlier types
    total_outliers = (df['pm25_flag'] > 0).sum()
    print(f"\n📋 PRIMARY CLEANING SUMMARY:")
    print("-" * 40)
    print(f"Duplicates: {duplicates_removed}")
    print(f"Negative/zero: {negative_zero_count}")
    print(f"Physically impossible: {impossible_count}")
    print(f"TOTAL REMOVED: {total_outliers + duplicates_removed}")
    
    return df, primary_stats

def correct_late_measurements(df, time_column='date', station_column='station_name', threshold_seconds=15, keep='last'):
    """Correction of delayed measurements."""
    df = df.copy()
    df['original_date'] = df[time_column]
    df['rounded_date'] = df[time_column].dt.floor('min')
    df['seconds'] = df[time_column].dt.second
    df = df.sort_values(by=[station_column, time_column])
    corrected_rows = []
    
    for station in df[station_column].unique():
        station_data = df[df[station_column] == station].sort_values(by=time_column)
        for i in range(1, len(station_data)):
            prev_row, curr_row = station_data.iloc[i-1], station_data.iloc[i]
            if prev_row['rounded_date'] == curr_row['rounded_date']:
                continue
            diff_minutes = (curr_row['rounded_date'] - prev_row['rounded_date']).total_seconds() // 60
            if diff_minutes > 1 and curr_row['seconds'] < threshold_seconds:
                missing_time = prev_row['rounded_date'] + pd.Timedelta(minutes=1)
                corrected_row = curr_row.copy()
                corrected_row['rounded_date'] = missing_time
                corrected_row['corrected'] = True
                corrected_rows.append(corrected_row)
    
    if corrected_rows:
        df = pd.concat([df, pd.DataFrame(corrected_rows)], ignore_index=True)
    df = df.drop_duplicates(subset=[station_column, 'rounded_date'], keep=keep)
    df[time_column] = df['rounded_date']
    df.drop(columns=['rounded_date', 'seconds'], errors='ignore', inplace=True)
    return df

def minute_to_hour_full(df_min, min_good=40, min_weak=30):
    """Aggregate minute data to hourly + create calendar of all hours."""
    result = []
    for app_id in df_min['app_id'].unique():
        df_station = df_min[df_min['app_id'] == app_id].copy()
        if df_station.empty:
            continue
        dt_min = df_station['date'].min().floor('h')
        dt_max = df_station['date'].max().ceil('h')
        full_hours = pd.date_range(dt_min, dt_max, freq='h')
        # Calendar for station
        calendar = pd.DataFrame({'app_id': app_id, 'date': full_hours})
        # Aggregate by available minute data
        g = df_station.groupby([pd.Grouper(key='date', freq='h')])['pm25']
        agg = g.agg(['mean', 'count']).rename(columns={'mean': 'pm25_hourly'})
        agg['hour_flag'] = np.select(
            [agg['count'] >= min_good, agg['count'] >= min_weak],
            ['good', 'weak'], default='missing'
        )
        agg.loc[agg['hour_flag'] == 'missing', 'pm25_hourly'] = np.nan
        agg = agg.reset_index()
        # Merge calendar and aggregation
        merged = calendar.merge(agg, how='left', on='date')
        # app_id always fill (if NaN — will fill)
        merged['app_id'] = app_id
        # hour_flag if NaN — means no minute data at all
        merged['hour_flag'] = merged['hour_flag'].fillna('missing')
        result.append(merged)
    return pd.concat(result, ignore_index=True)

def aggregate_to_hourly_full(df, station_mapping):
    """Aggregate data to hourly for all stations."""
    print("\n⏰ AGGREGATING TO HOURLY DATA")
    print("-" * 40)
    
    df['date'] = pd.to_datetime(df['date'])
    hourly_list = []
    
    for app_id, nice_name in station_mapping.items():
        df_raw = df[df['app_id'] == int(app_id)].copy()
        if df_raw.empty:
            print(f'⚠️ No data for {nice_name}')
            continue
        df_corr = correct_late_measurements(df_raw, station_column='app_id')
        df_corr['date'] = df_corr['date'].dt.floor('min')
        if 'pm25' not in df_corr.columns:
            df_corr.rename(columns={'pm2_5': 'pm25'}, inplace=True)
        hourly = minute_to_hour_full(df_corr)
        hourly['station_name'] = nice_name
        hourly_list.append(hourly)
        print(f'✅ {nice_name}: hourly DataFrame ready, {len(hourly)} rows')
    
    return pd.concat(hourly_list, ignore_index=True)

# Function apply_secondary_outlier_filter_hourly removed - using apply_station_threshold_outlier_filter for consistency

def analyze_pm25_percentiles(df_hourly, station_mapping):
    """Analyze PM2.5 distribution by percentiles before secondary filtering."""
    print("\n📊 PM2.5 DISTRIBUTION ANALYSIS BY PERCENTILES")
    print("-" * 60)
    
    # Remove NaN values
    pm25_data = df_hourly['pm25_hourly'].dropna()
    
    print(f"Total valid PM2.5 measurements: {len(pm25_data):,}")
    print(f"Missing values: {df_hourly['pm25_hourly'].isna().sum():,}")
    
    # Basic statistics
    stats = pm25_data.describe(percentiles=[0.5, 0.75, 0.9, 0.95, 0.99, 0.995, 0.996, 0.9961, 0.997, 0.999])
    print(f"\nBasic PM2.5 statistics:")
    print(f"  Mean: {stats['mean']:.2f} µg/m³")
    print(f"  Median: {stats['50%']:.2f} µg/m³")
    print(f"  Standard deviation: {stats['std']:.2f} µg/m³")
    print(f"  Minimum: {stats['min']:.2f} µg/m³")
    print(f"  Maximum: {stats['max']:.2f} µg/m³")
    
    # Percentile analysis
    print(f"\nPM2.5 percentiles:")
    percentiles = [0.75, 0.9, 0.95, 0.99, 0.995, 0.996, 0.9961, 0.997, 0.999]
    for p in percentiles:
        val = pm25_data.quantile(p)
        print(f"  {p*100:.1f}th percentile: {val:.2f} µg/m³")
    
    return {
        'total_measurements': len(pm25_data),
        'max_value': pm25_data.max()
    }

# Station analysis plots removed - not needed for article reproduction according to technical plan
# These plots were used for exploratory data analysis during development

def create_data_quality_table(df_hourly, station_mapping):
    """Create Table 3 - Data quality characteristics and PM2.5 statistics."""
    print("\n📊 CREATING TABLE 3 - DATA QUALITY CHARACTERISTICS")
    print("-" * 60)
    
    # Use outputs/tables directory according to clean room structure
    tables_dir = Path('outputs/tables')
    tables_dir.mkdir(exist_ok=True, parents=True)
    
    # Results for each station
    quality_results = []
    
    for app_id, station_name in station_mapping.items():
        # Filter data for specific station
        station_data = df_hourly[df_hourly['app_id'] == int(app_id)].copy()
        
        if len(station_data) == 0:
            continue
        
        # 1. Data period (in days)
        start_date = station_data['date'].min()
        end_date = station_data['date'].max()
        period_days = (end_date - start_date).days
        
        # 2. Data completeness (%)
        total_hours = len(station_data)
        valid_hours = station_data['pm25_hourly'].notna().sum()
        completeness = (valid_hours / total_hours) * 100
        
        # 3. PM2.5 statistics
        pm25_valid = station_data['pm25_hourly'].dropna()
        mean_pm25 = pm25_valid.mean() if len(pm25_valid) > 0 else np.nan
        max_pm25 = pm25_valid.max() if len(pm25_valid) > 0 else np.nan
        
        # Save results
        quality_results.append({
            'Station': station_name,
            'Data_Completeness': completeness,
            'Period_days': period_days,
            'Mean_PM25': mean_pm25,
            'Max_PM25': max_pm25,
            'Total_hours': total_hours,
            'Valid_hours': valid_hours,
            'Start_date': start_date,
            'End_date': end_date
        })
    
    # Create DataFrame with results
    quality_df = pd.DataFrame(quality_results)
    
    # Display table
    print("\n📋 DATA QUALITY TABLE:")
    print("-" * 80)
    print(f"{'Station':<15} {'Completeness (%)':<12} {'Period (days)':<12} {'Mean PM2.5':<15} {'Max PM2.5':<12}")
    print("-" * 80)
    
    for _, row in quality_df.iterrows():
        print(f"{row['Station']:<15} {row['Data_Completeness']:<12.1f} {row['Period_days']:<12} {row['Mean_PM25']:<15.1f} {row['Max_PM25']:<12.1f}")
    
    print("-" * 80)
    
    # Additional statistics
    print(f"\n📈 ADDITIONAL STATISTICS:")
    print("-" * 60)
    print(f"Total number of hours: {quality_df['Total_hours'].sum():,}")
    print(f"Total number of valid hours: {quality_df['Valid_hours'].sum():,}")
    print(f"Average data completeness: {quality_df['Data_Completeness'].mean():.1f}%")
    print(f"Data period: {quality_df['Start_date'].min().strftime('%Y-%m-%d')} - {quality_df['End_date'].max().strftime('%Y-%m-%d')}")
    
    # Save results to Excel with correct name and path according to technical plan
    output_file = tables_dir / 'table3_data_quality_characteristics.xlsx'
    
    # Create formatted table for saving
    output_df = quality_df[['Station', 'Data_Completeness', 'Period_days', 'Mean_PM25', 'Max_PM25']].copy()
    output_df.columns = ['Station', 'Data Completeness (%)', 'Period (days)', 'Mean PM₂.₅ (µg/m³)', 'Max PM₂.₅ (µg/m³)']
    
    # Round values
    output_df['Data Completeness (%)'] = output_df['Data Completeness (%)'].round(1)
    output_df['Mean PM₂.₅ (µg/m³)'] = output_df['Mean PM₂.₅ (µg/m³)'].round(1)
    output_df['Max PM₂.₅ (µg/m³)'] = output_df['Max PM₂.₅ (µg/m³)'].round(1)
    
    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        output_df.to_excel(writer, sheet_name='Data Quality', index=False)
        
        # Get workbook for formatting
        workbook = writer.book
        worksheet = writer.sheets['Data Quality']
        
        # Auto-adjust column widths
        for column in worksheet.columns:
            max_length = 0
            column_letter = column[0].column_letter
            for cell in column:
                try:
                    if len(str(cell.value)) > max_length:
                        max_length = len(str(cell.value))
                except:
                    pass
            adjusted_width = min(max_length + 2, 50)
            worksheet.column_dimensions[column_letter].width = adjusted_width
    
    print(f"✅ Table 3 (Data Quality Characteristics) saved: {output_file}")
    
    # Create text report (optional)
    report_file = tables_dir / 'table3_data_quality_report.md'
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("# PM2.5 Air Quality Monitoring Data Quality Report\n\n")
        f.write("## Data Quality Characteristics Table\n\n")
        f.write("| Station | Data Completeness (%) | Period (days) | Mean PM₂.₅ (µg/m³) | Max PM₂.₅ (µg/m³) |\n")
        f.write("|---------|-------------------|--------------|----------------------|-------------------|\n")
        
        for _, row in quality_df.iterrows():
            f.write(f"| {row['Station']} | {row['Data_Completeness']:.1f} | {row['Period_days']} | {row['Mean_PM25']:.1f} | {row['Max_PM25']:.1f} |\n")
        
        f.write(f"\n## General Statistics\n\n")
        f.write(f"- **Total period:** {quality_df['Start_date'].min().strftime('%Y-%m-%d')} - {quality_df['End_date'].max().strftime('%Y-%m-%d')}\n")
        f.write(f"- **Average data completeness:** {quality_df['Data_Completeness'].mean():.1f}%\n")
        f.write(f"- **Total number of hours:** {quality_df['Total_hours'].sum():,}\n")
        f.write(f"- **Valid hours:** {quality_df['Valid_hours'].sum():,}\n")
        f.write(f"- **Missing hours:** {quality_df['Total_hours'].sum() - quality_df['Valid_hours'].sum():,}\n")
    
    print(f"✅ Data quality report saved: {report_file}")
    
    return quality_df

def create_outlier_detection_table(primary_stats, secondary_stats, station_mapping, df_hourly):
    """Create Table 2 - Outlier detection and removal results by monitoring station."""
    print("\n📊 CREATING TABLE 2 - OUTLIER DETECTION RESULTS")
    print("-" * 80)
    
    tables_dir = Path('outputs/tables')
    tables_dir.mkdir(exist_ok=True, parents=True)
    
    # Prepare results for each station according to article format
    outlier_results = []
    total_valid_obs = 0
    total_threshold_removals = 0
    total_spike_removals = 0
    total_removed = 0
    
    for app_id, station_name in station_mapping.items():
        # Get valid observations count (before any cleaning)
        station_data = df_hourly[df_hourly['app_id'] == int(app_id)]['pm25_hourly'].dropna()
        valid_observations = len(station_data)
        
        # Get secondary cleaning stats  
        secondary_data = secondary_stats.get(int(app_id), {})
        
        # Calculate 99.5th percentile in log₁₀ space
        if len(station_data) > 0:
            x = np.log10(station_data + 1)
            log_percentile_995 = x.quantile(0.995)
        else:
            log_percentile_995 = 0
        
        # Get threshold and removal counts
        threshold_value = secondary_data.get('threshold_value', 0)
        threshold_removals = secondary_data.get('threshold_removed', 0)
        spike_removals = secondary_data.get('spikes_removed', 0)
        total_station_removed = threshold_removals + spike_removals
        
        # Calculate removal rate
        removal_rate = (total_station_removed / valid_observations * 100) if valid_observations > 0 else 0
        
        outlier_results.append({
            'Station': station_name,
            'Valid_Observations': valid_observations,
            'Log_995_Percentile': log_percentile_995,
            'Station_Threshold': threshold_value,
            'Threshold_Removals': threshold_removals,
            'Spike_Removals': spike_removals,
            'Total_Removed': total_station_removed,
            'Removal_Rate': removal_rate
        })
        
        # Accumulate totals
        total_valid_obs += valid_observations
        total_threshold_removals += threshold_removals
        total_spike_removals += spike_removals
        total_removed += total_station_removed
    
    # Add total row
    total_removal_rate = (total_removed / total_valid_obs * 100) if total_valid_obs > 0 else 0
    outlier_results.append({
        'Station': 'Total',
        'Valid_Observations': total_valid_obs,
        'Log_995_Percentile': '—',
        'Station_Threshold': '—',
        'Threshold_Removals': total_threshold_removals,
        'Spike_Removals': total_spike_removals,
        'Total_Removed': total_removed,
        'Removal_Rate': total_removal_rate
    })
    
    # Create DataFrame
    outlier_df = pd.DataFrame(outlier_results)
    
    # Display table matching article format
    print("\n📋 TABLE 2 - OUTLIER DETECTION AND REMOVAL RESULTS:")
    print("-" * 120)
    print(f"{'Station':<15} {'Valid Obs':<10} {'99.5th %ile':<12} {'Threshold':<12} {'Thresh Rem':<11} {'Spike Rem':<10} {'Total Rem':<10} {'Rate (%)':<8}")
    print("-" * 120)
    
    for _, row in outlier_df.iterrows():
        if row['Station'] == 'Total':
            print("-" * 120)
        
        if isinstance(row['Log_995_Percentile'], str):  # Total row
            print(f"{row['Station']:<15} {row['Valid_Observations']:<10} {row['Log_995_Percentile']:<12} {row['Station_Threshold']:<12} {row['Threshold_Removals']:<11} {row['Spike_Removals']:<10} {row['Total_Removed']:<10} {row['Removal_Rate']:<8.2f}")
        else:
            print(f"{row['Station']:<15} {row['Valid_Observations']:<10} {row['Log_995_Percentile']:<12.4f} {row['Station_Threshold']:<12.1f} {row['Threshold_Removals']:<11} {row['Spike_Removals']:<10} {row['Total_Removed']:<10} {row['Removal_Rate']:<8.2f}")
    
    print("-" * 120)
    
    # Save to Excel with proper formatting matching article
    output_file = tables_dir / 'table2_outlier_detection_results.xlsx'
    
    # Create formatted table for export
    export_df = outlier_df.copy()
    export_df.columns = [
        'Station', 'Valid Observations', '99.5th Percentile (log₁₀)', 'Station Threshold (μg/m³)', 
        'Station Threshold Removals', 'Spike Removals', 'Total Removed', 'Removal Rate (%)'
    ]
    
    # Format the log percentile column for display
    export_df['99.5th Percentile (log₁₀)'] = export_df['99.5th Percentile (log₁₀)'].apply(
        lambda x: '—' if isinstance(x, str) else f"{x:.4f}"
    )
    
    # Format the threshold column for display
    export_df['Station Threshold (μg/m³)'] = export_df['Station Threshold (μg/m³)'].apply(
        lambda x: '—' if isinstance(x, str) else f"{x:.1f}"
    )
    
    # Format removal rate
    export_df['Removal Rate (%)'] = export_df['Removal Rate (%)'].apply(lambda x: f"{x:.2f}")
    
    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        export_df.to_excel(writer, sheet_name='Table 2', index=False)
        
        # Auto-adjust column widths
        workbook = writer.book
        worksheet = writer.sheets['Table 2']
        
        for column in worksheet.columns:
            max_length = 0
            column_letter = column[0].column_letter
            for cell in column:
                try:
                    if len(str(cell.value)) > max_length:
                        max_length = len(str(cell.value))
                except:
                    pass
            adjusted_width = min(max_length + 2, 30)
            worksheet.column_dimensions[column_letter].width = adjusted_width
    
    print(f"✅ Table 2 (Outlier Detection Results) saved: {output_file}")
    
    return outlier_df

def apply_station_threshold_outlier_filter(df_hourly, pm_column="pm25_hourly", station_id_column="app_id"):
    """Secondary cleaning of hourly PM2.5 data (station thresholds + spike removal)."""
    print("\n🔍 SECONDARY CLEANING (STATION THRESHOLDS)")
    print("-" * 50)
    
    if pm_column not in df_hourly.columns:
        print(f"⚠️ Column '{pm_column}' not found in DataFrame. Cleaning will not be applied.")
        return df_hourly, {}

    df_filtered = df_hourly.copy()
    df_filtered['outlier_flag'] = 0
    
    # Statistics collection for Table 2
    secondary_stats = {}
    
    # 1. Calculate station thresholds
    print("\n📊 CALCULATING STATION THRESHOLDS:")
    print("-" * 60)
    print(f"{'Station':<15} {'Count':<8} {'99.5%':<10} {'Threshold':<10} {'>900':<12}")
    print("-" * 60)
    
    station_thresholds = {}
    
    for app_id in df_filtered[station_id_column].unique():
        station_data = df_filtered[df_filtered[station_id_column] == app_id][pm_column].dropna()
        
        if len(station_data) == 0:
            continue
        
        # Log transformation: log10(PM2.5 + 1)
        x = np.log10(station_data + 1)
        
        # 99.5th percentile in log space
        log_percentile = x.quantile(0.995)
        
        # Inverse transformation
        threshold_raw = 10**log_percentile - 1
        
        # Cap with physical ceiling
        threshold = min(threshold_raw, 900)
        station_thresholds[app_id] = threshold
        
        # Count values > 900 for this station (will be removed later)
        above_900_station = (df_filtered[pm_column] > 900) & (df_filtered[station_id_column] == app_id)
        above_900_count = above_900_station.sum()
        
        print(f"app_{app_id:<10} {len(station_data):<8} {log_percentile:<10.4f} {threshold:<10.1f} {above_900_count:<12}")
    
    # 2. Apply station thresholds
    print(f"\n🎯 APPLYING STATION THRESHOLDS:")
    print("-" * 50)
    
    station_removals = {}  # Dictionary for storing removals by station
    
    for app_id, threshold in station_thresholds.items():
        above_threshold = (df_filtered[pm_column] > threshold) & (df_filtered[station_id_column] == app_id)
        df_filtered.loc[above_threshold, 'outlier_flag'] = 1
        
        count_removed = above_threshold.sum()
        station_data = df_filtered[df_filtered[station_id_column] == app_id][pm_column].dropna()
        percent_removed = (count_removed / len(station_data)) * 100 if len(station_data) > 0 else 0
        
        station_removals[app_id] = {'threshold_removed': count_removed, 'total_data': len(station_data)}
        print(f"app_{app_id}: threshold {threshold:.1f} µg/m³ → removed {count_removed} ({percent_removed:.2f}%)")
    
    # 3. Remove "spikes" (pm25 > 200 and pm25 > 3 * previous value)
    print(f"\n🔍 REMOVING 'SPIKES':")
    print("-" * 40)
    
    # Sort data by station and time
    df_filtered = df_filtered.sort_values([station_id_column, 'date'])
    
    # Create column with previous value for each station
    df_filtered['previous_pm'] = df_filtered.groupby(station_id_column)[pm_column].shift(1)
    
    # Condition for "spikes"
    needle_condition = (df_filtered[pm_column] > 200) & (df_filtered[pm_column] > 3 * df_filtered['previous_pm'])
    df_filtered.loc[needle_condition, 'outlier_flag'] = 2
    
    needles_removed = needle_condition.sum()
    print(f"✅ Removed {needles_removed} 'spikes' (pm25 > 200 and pm25 > 3×previous)")
    
    # Count "spikes" by station
    for app_id in station_removals.keys():
        needle_station = (needle_condition) & (df_filtered[station_id_column] == app_id)
        station_removals[app_id]['spikes_removed'] = needle_station.sum()
    
    # Remove helper column
    df_filtered.drop(columns=['previous_pm'], inplace=True, errors='ignore')
    
    # Replace outliers with NaN
    df_filtered.loc[df_filtered['outlier_flag'] > 0, pm_column] = np.nan
    
    # Summary of outlier types
    total_outliers = (df_filtered['outlier_flag'] > 0).sum()
    
    print(f"\n📋 SECONDARY CLEANING SUMMARY:")
    print("-" * 40)
    print(f"Above station thresholds: {(df_filtered['outlier_flag'] == 1).sum()}")
    print(f"'Spikes': {(df_filtered['outlier_flag'] == 2).sum()}")
    print(f"TOTAL REMOVED: {total_outliers}")
    
    # Combined table with results by station
    print(f"\n📊 COMBINED RESULTS TABLE BY STATION:")
    print("-" * 100)
    print(f"{'Station':<15} {'Count':<8} {'99.5%':<10} {'Threshold':<10} {'Removed':<8} {'Spikes':<8} {'Total %':<10}")
    print("-" * 100)
    
    for app_id, threshold in station_thresholds.items():
        if app_id in station_removals:
            stats = station_removals[app_id]
            total_removed = (stats['threshold_removed'] + 
                           stats['spikes_removed'])
            total_percent = (total_removed / stats['total_data']) * 100 if stats['total_data'] > 0 else 0
            
            # Get 99.5% percentile for this station
            station_data = df_hourly[df_hourly[station_id_column] == app_id][pm_column].dropna()
            x = np.log10(station_data + 1)
            log_percentile = x.quantile(0.995)
            
            print(f"app_{app_id:<10} {stats['total_data']:<8} {log_percentile:<10.4f} {threshold:<10.1f} {stats['threshold_removed']:<8} {stats['spikes_removed']:<8} {total_percent:<10.2f}%")
    
    print("-" * 100)
    
    # Convert station_removals to secondary_stats format for compatibility
    for app_id, stats in station_removals.items():
        secondary_stats[app_id] = {
            'threshold_removed': stats['threshold_removed'],
            'spikes_removed': stats['spikes_removed'],
            'total_removed': stats['threshold_removed'] + stats['spikes_removed'],
            'total_data': stats['total_data'],
            'threshold_value': station_thresholds.get(app_id, 0)
        }
    
    # Remove flag
    df_filtered.drop(columns=['outlier_flag'], inplace=True, errors='ignore')
    
    return df_filtered, secondary_stats

def prep_meteo():
    """Prepare meteorological data."""
    print("\n🌤️ PREPARING METEOROLOGICAL DATA")
    print("-" * 40)
    
    try:
        meteo_raw = pd.read_csv('data/UASP.07.05.2024.20.07.2025.1.0.0.ru.utf8.00000000.csv', 
                               sep=';', skiprows=6, encoding='utf-8')
        
        df = meteo_raw.rename(columns={
            'Местное время в Павлодаре (аэропорт)': 'date',
            'T': 'air_temperature',
            'U': 'air_humidity',
            'Ff': 'Ff',
            'DD': 'DD'
        })
        
        df['date'] = pd.to_datetime(df['date'], dayfirst=True).dt.tz_localize('Asia/Almaty')
        
        for col in ['air_temperature', 'air_humidity', 'Ff']:
            df[col] = pd.to_numeric(df[col].astype(str).str.replace(',', '.', regex=False).str.extract(r'([-+]?\d*\.\d+|\d+)')[0], errors='coerce')
        
        wind_map = {
            "Ветер, дующий с севера": 0,
            "Ветер, дующий с северо-северо-востока": 22.5,
            "Ветер, дующий с северо-востока": 45,
            "Ветер, дующий с востоко-северо-востока": 67.5,
            "Ветер, дующий с востока": 90,
            "Ветер, дующий с востоко-юго-востока": 112.5,
            "Ветер, дующий с юго-востока": 135,
            "Ветер, дующий с юго-юго-востока": 157.5,
            "Ветер, дующий с юга": 180,
            "Ветер, дующий с юго-юго-запада": 202.5,
            "Ветер, дующий с юго-запада": 225,
            "Ветер, дующий с западо-юго-запада": 247.5,
            "Ветер, дующий с запада": 270,
            "Ветер, дующий с западо-северо-запада": 292.5,
            "Ветер, дующий с северо-запада": 315,
            "Ветер, дующий с северо-северо-запада": 337.5,
            "Штиль, безветрие": np.nan,
            "Переменное направление": np.nan
        }
        
        df['DD'] = df['DD'].map(wind_map)
        df = df[['date', 'air_temperature', 'air_humidity', 'Ff', 'DD']].set_index('date').resample('h').ffill().reset_index()
        
        # Fill missing values in meteorological data
        for col in ['air_temperature', 'air_humidity', 'Ff', 'DD']:
            df[col] = df[col].interpolate(method='linear').ffill().bfill()
        
        df['date'] = df['date'].dt.tz_localize(None)
        print(f"✅ Meteorological data prepared: {len(df)} records")
        return df
        
    except FileNotFoundError:
        print("⚠️ Meteorological data file not found. Creating empty meteorological data.")
        return pd.DataFrame(columns=['date', 'air_temperature', 'air_humidity', 'Ff', 'DD'])

def add_time_features(df):
    """Add temporal features."""
    df = df.copy()
    df['hour'] = df['date'].dt.hour
    df['season'] = (df['date'].dt.month % 12 // 3).astype(int)
    return df

def save_data_summary(df, filename):
    """Save data summary."""
    print(f"\n📊 DATA SUMMARY: {filename}")
    print("-" * 40)
    print(f"Number of rows: {len(df)}")
    print(f"Number of columns: {len(df.columns)}")
    print("Column names:")
    print(df.columns.tolist())
    print("Data types:")
    print(df.dtypes)
    print("Missing values:")
    print(df.isnull().sum())


def compute_gap_lengths(mask):
    """Compute gap lengths from boolean mask."""
    lengths = []
    current_gap = 0
    for val in mask:
        if val:
            current_gap += 1
        else:
            if current_gap > 0:
                lengths.append(current_gap)
                current_gap = 0
    if current_gap > 0:
        lengths.append(current_gap)
    return lengths


def compute_gap_stats(df_hourly, station_mapping):
    """Compute gap statistics for each station."""
    records = []
    gap_distribution_rows = []

    for app_id, station_name in station_mapping.items():
        station_df = df_hourly[df_hourly['app_id'] == int(app_id)].copy()
        if station_df.empty:
            continue
        station_df = station_df.sort_values('date')
        missing_mask = station_df['pm25_hourly'].isna().tolist()
        gaps = compute_gap_lengths(missing_mask)

        median_gap = float(np.median(gaps)) if len(gaps) > 0 else 0.0
        perc_over_24 = (sum(1 for g in gaps if g > 24) / len(gaps) * 100.0) if len(gaps) > 0 else 0.0
        has_over_300 = int(any(g > 300 for g in gaps))

        records.append({
            'Station': station_name,
            'Num_Gaps': len(gaps),
            'Median_Gap_Hours': median_gap,
            'Percent_Gaps_>24h': perc_over_24,
            'Has_Gap_>300h': has_over_300,
        })

        for g in gaps:
            gap_distribution_rows.append({'Station': station_name, 'Gap_Length_Hours': g})

    gap_stats_df = pd.DataFrame(records)
    gap_dist_df = pd.DataFrame(gap_distribution_rows)

    # Network-level summary for >24h
    if not gap_dist_df.empty:
        total_events = len(gap_dist_df)
        total_events_over_24 = (gap_dist_df['Gap_Length_Hours'] > 24).sum()
        event_share_over_24 = total_events_over_24 / total_events * 100.0
        # Hour-weighted share
        total_missing_hours = gap_dist_df['Gap_Length_Hours'].sum()
        total_missing_hours_over_24 = gap_dist_df.loc[gap_dist_df['Gap_Length_Hours'] > 24, 'Gap_Length_Hours'].sum()
        hour_share_over_24 = (total_missing_hours_over_24 / total_missing_hours * 100.0) if total_missing_hours > 0 else 0.0
    else:
        event_share_over_24 = 0.0
        hour_share_over_24 = 0.0

    network_row = pd.DataFrame([{
        'Station': 'ALL',
        'Num_Gaps': int(gap_dist_df.shape[0]),
        'Median_Gap_Hours': float(np.median(gap_dist_df['Gap_Length_Hours'])) if not gap_dist_df.empty else 0.0,
        'Percent_Gaps_>24h': event_share_over_24,
        'Has_Gap_>300h': int((gap_dist_df['Gap_Length_Hours'] > 300).any()) if not gap_dist_df.empty else 0,
        'Percent_Missing_Hours_in_Gaps_>24h': hour_share_over_24,
    }])

    gap_stats_df = pd.concat([gap_stats_df, network_row], ignore_index=True)
    return gap_stats_df, gap_dist_df


def compute_monthly_completeness(df_hourly, station_mapping):
    """Compute monthly completeness matrix for each station."""
    df = df_hourly.copy()
    df['year_month'] = df['date'].dt.to_period('M')
    all_months = sorted(df['year_month'].unique())

    # Matrix: rows = months, cols = stations
    rows = []
    for ym in all_months:
        row = {'YearMonth': str(ym)}
        month_df = df[df['year_month'] == ym]
        for app_id, station_name in station_mapping.items():
            sub = month_df[month_df['app_id'] == int(app_id)]
            if len(sub) == 0:
                row[station_name] = np.nan
                continue
            completeness = (sub['pm25_hourly'].notna().sum() / len(sub)) * 100.0
            row[station_name] = completeness
        rows.append(row)
    monthly_matrix = pd.DataFrame(rows)

    # Seasonal averages per station
    season_map = {12: 'winter', 1: 'winter', 2: 'winter', 3: 'spring', 4: 'spring', 5: 'spring',
                  6: 'summer', 7: 'summer', 8: 'summer', 9: 'autumn', 10: 'autumn', 11: 'autumn'}
    df['season'] = df['date'].dt.month.map(season_map)
    seasonal_records = []
    for app_id, station_name in station_mapping.items():
        st = df[df['app_id'] == int(app_id)].copy()
        if st.empty:
            continue
        st['year_month'] = st['date'].dt.to_period('M')
        # compute completeness per month, then average by season
        month_comp = st.groupby(['season', 'year_month'])['pm25_hourly'].apply(lambda x: x.notna().mean() * 100.0).reset_index()
        for season in ['winter', 'spring', 'summer', 'autumn']:
            val = month_comp[month_comp['season'] == season]['pm25_hourly'].mean()
            seasonal_records.append({'Station': station_name, 'Season': season, 'Avg_Completeness_%': val})
    seasonal_df = pd.DataFrame(seasonal_records)
    return monthly_matrix, seasonal_df


def _bootstrap_ecdf_ci(values, x_grid, n_boot=500, seed=42):
    """Compute bootstrap confidence intervals for ECDF."""
    rng = np.random.default_rng(seed)
    n = values.shape[0]
    if n == 0:
        return np.full((2, x_grid.shape[0]), np.nan)
    samples = rng.integers(0, n, size=(n_boot, n))
    boot_cdfs = np.empty((n_boot, x_grid.shape[0]), dtype=float)
    for i in range(n_boot):
        sample_vals = values[samples[i]]
        sample_vals.sort()
        # ECDF at each x: P(X <= x)
        boot_cdfs[i] = np.searchsorted(sample_vals, x_grid, side='right') / n
    lower = np.percentile(boot_cdfs, 2.5, axis=0)
    upper = np.percentile(boot_cdfs, 97.5, axis=0)
    return np.vstack([lower, upper])


def create_figure4_completeness(df_hourly, station_mapping):
    """Create Figure 4: Temporal completeness and gap distribution."""
    print("\n📊 CREATING FIGURE 4 - TEMPORAL COMPLETENESS AND GAP DISTRIBUTION")
    print("-" * 70)
    
    # Panel A: monthly completeness matrix
    monthly_matrix, _ = compute_monthly_completeness(df_hourly, station_mapping)
    # Convert YearMonth to datetime index for plotting
    monthly_matrix = monthly_matrix.copy()
    # Robust parsing of YearMonth which is stored as string like '2024-05'
    if not np.issubdtype(monthly_matrix['YearMonth'].dtype, np.datetime64):
        ym_str = monthly_matrix['YearMonth'].astype(str)
        try:
            ym_period = pd.PeriodIndex(ym_str, freq='M')
            monthly_matrix['YearMonth'] = ym_period.to_timestamp(how='start')
        except Exception:
            monthly_matrix['YearMonth'] = pd.to_datetime(ym_str)

    # Panel B: gap distribution
    _, gap_dist_df = compute_gap_stats(df_hourly, station_mapping)

    # Stations and color palette (consistent across both panels)
    stations = list(station_mapping.values())
    # Distinct, non-shade colors (colorblind-friendly inspired)
    palette = ['#4E79A7', '#F28E2B', '#E15759', '#76B7B2', '#59A14F']
    color_map = {st: palette[i % len(palette)] for i, st in enumerate(stations)}

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), constrained_layout=False)
    ax_a, ax_b = axes

    # Panel A: Monthly completeness per station as grouped bar charts (color palette shared with Panel B)
    # Prepare x positions and labels
    time_index = monthly_matrix['YearMonth']
    x = np.arange(len(time_index))
    n_st = len(stations)
    width = 0.8 / max(n_st, 1)
    for idx, st in enumerate(stations):
        if st not in monthly_matrix.columns:
            continue
        offsets = (idx - (n_st - 1) / 2.0) * width
        ax_a.bar(
            x + offsets,
            monthly_matrix[st].values,
            width=width,
            label=st,
            color=color_map[st],
            alpha=0.9,
        )
    ax_a.axhline(70.0, color='black', linestyle='--', linewidth=1.2, alpha=0.8, label='70% threshold')
    ax_a.set_ylabel('Monthly completeness (%)')
    ax_a.set_title('A. Monthly data completeness by station (bars)')
    # X ticks formatting
    labels = pd.to_datetime(time_index).dt.strftime('%Y-%m')
    step = max(1, len(labels) // 12)
    ax_a.set_xticks(x[::step])
    ax_a.set_xticklabels(labels[::step], rotation=45, ha='right')
    ax_a.set_xlim(x.min() - 0.5, x.max() + 0.5)
    ax_a.set_ylim(0, 100)
    ax_a.grid(True, axis='y', alpha=0.25)
    # No legend on Panel A (legends will be placed on Panel B)

    # Panel B: ECDF of gap lengths with bootstrap 95% CI
    thresholds = [5, 12, 24, 48, 72]
    for idx, st in enumerate(stations):
        st_gaps = gap_dist_df.loc[gap_dist_df['Station'] == st, 'Gap_Length_Hours']
        values = st_gaps.values.astype(float)
        if values.size == 0:
            continue
        # Focus the grid up to 300 hours to keep figure readable
        xmax = int(min(300, np.nanmax(values)))
        x_grid = np.arange(0, xmax + 1)
        # ECDF
        sorted_vals = np.sort(values)
        ecdf = np.searchsorted(sorted_vals, x_grid, side='right') / sorted_vals.size
        # Bootstrap CI
        ci = _bootstrap_ecdf_ci(sorted_vals, x_grid, n_boot=500, seed=123 + idx)
        color = color_map.get(st, '#666666')
        ax_b.plot(x_grid, ecdf, color=color, linewidth=2.0, label=st)
        ax_b.fill_between(x_grid, ci[0], ci[1], color=color, alpha=0.15, linewidth=0)

    for t in thresholds:
        ax_b.axvline(t, color='black', linestyle='--', linewidth=1.0, alpha=0.5)
        ax_b.text(t, 0.02, str(t), rotation=90, va='bottom', ha='right', fontsize=8, color='black', alpha=0.7)

    ax_b.set_xlim(0, 300)
    ax_b.set_ylim(0, 1.0)
    ax_b.set_xlabel('Gap length (hours)')
    ax_b.set_ylabel('ECDF')
    ax_b.set_title('B. ECDF of gap lengths with 95% CI (bootstrap)')
    ax_b.grid(True, alpha=0.25)
    # Legend on Panel B (bottom-right) to avoid overlap with curves
    ax_b.legend(loc='lower right', bbox_to_anchor=(0.98, 0.02), ncol=1, fontsize=9, frameon=False)

    # Save figure
    figures_dir = Path('outputs/figures')
    figures_dir.mkdir(exist_ok=True, parents=True)
    out_path = figures_dir / 'figure4_temporal_completeness_and_gap_ecdf.png'
    
    # Adjust spacing between panels
    plt.subplots_adjust(top=0.93, hspace=0.35)
    plt.savefig(out_path, dpi=600, bbox_inches='tight')
    plt.close(fig)
    
    print(f"✅ Figure 4 saved: {out_path}")
    return out_path

def create_figure_s1_completeness(df_hourly, station_mapping):
    """Create Figure S1: Monthly PM₂.₅ data completeness summary."""
    print("\n📊 CREATING FIGURE S1 - MONTHLY COMPLETENESS SUMMARY")
    print("-" * 70)
    
    # Create figure with subplots for each station (2x3 grid for 5 stations)
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    # Color scheme
    colors = ['#2E8B57', '#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    
    for idx, (app_id, station_name) in enumerate(station_mapping.items()):
        station_data = df_hourly[df_hourly['app_id'] == int(app_id)].copy()
        
        # Group by months and calculate completeness
        monthly_completeness = station_data.groupby(station_data['date'].dt.to_period('M'))['pm25_hourly'].apply(
            lambda x: (x.notna().sum() / len(x)) * 100
        )
        
        # Create subplot
        ax = axes[idx]
        months = [str(m) for m in monthly_completeness.index]
        completeness = monthly_completeness.values
        
        # Main bar chart
        bars = ax.bar(months, completeness, color=colors[idx], alpha=0.7, edgecolor='black', linewidth=0.5)
        
        # 70% threshold line for comparison
        ax.axhline(y=70, color='red', linestyle='--', alpha=0.7, linewidth=2, label='70% threshold')
        
        # Add values on bars
        for bar, value in zip(bars, completeness):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                   f'{value:.0f}%', ha='center', va='bottom', fontsize=8, fontweight='bold')
        
        # Subplot configuration
        ax.set_title(f'{station_name}', fontsize=14, fontweight='bold')
        ax.set_ylabel('Completeness (%)', fontsize=12)
        ax.set_xlabel('Month', fontsize=12)
        ax.set_ylim(0, 100)
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        # Rotate month labels for readability
        ax.tick_params(axis='x', rotation=45)
        
        # Add statistics
        avg_completeness = completeness.mean()
        months_above_70 = (completeness > 70).sum()
        total_months = len(completeness)
        
        stats_text = f'Avg: {avg_completeness:.1f}%\n>70%: {months_above_70}/{total_months}'
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=10,
               verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # Hide the 6th subplot (index 5) since we only have 5 stations
    axes[5].axis('off')
    
    # Layout configuration
    plt.tight_layout()
    
    # Save figure
    figures_dir = Path('outputs/figures/supplementary')
    figures_dir.mkdir(exist_ok=True, parents=True)
    out_path = figures_dir / 'figure_s1_completeness_summary.png'
    
    plt.savefig(out_path, dpi=600, bbox_inches='tight')
    plt.close(fig)
    
    print(f"✅ Figure S1 saved: {out_path}")
    return out_path

def create_hourly_completeness_heatmap(df_hourly, station_name, parameter="pm25_hourly"):
    """
    Create hourly completeness heatmap for one station and parameter.
    Returns the heatmap data and metadata.
    """
    df_hourly = df_hourly.copy()
    df_hourly["date"] = pd.to_datetime(df_hourly["date"])

    first_record = df_hourly["date"].min()
    last_record = df_hourly["date"].max()

    if pd.isna(first_record) or pd.isna(last_record):
        print(f"⚠️ Cannot determine date range for {station_name}. Skipping.")
        return None, None, None

    first_month = first_record.replace(day=1, hour=0, minute=0, second=0)
    last_month = last_record.replace(day=1, hour=0, minute=0, second=0)
    month_range = pd.date_range(start=first_month, end=last_month, freq="MS")

    print(f"📊 PARAMETER: {parameter}, total rows: {len(df_hourly)}, NaN: {df_hourly[parameter].isna().sum()}")

    # Helper function to plot month
    def _plot_month(ax, month_str, month_df):
        print(f"   {month_str} {parameter}: NaN per month: {month_df[parameter].isna().sum()} / {len(month_df)}")
        days = pd.Timestamp(month_str).days_in_month
        hours_total = days * 24
        grid = np.full(hours_total, 2)  # 2 = outside measurement period

        month_start = pd.Timestamp(f"{month_str}-01")

        for _, row in month_df.iterrows():
            idx = (row["date"].day - 1) * 24 + row["date"].hour
            if pd.notna(row[parameter]):
                grid[idx] = 1  # data available

        for h in range(hours_total):
            dt = month_start + pd.Timedelta(hours=h)
            if first_record <= dt <= last_record and grid[h] == 2:
                grid[h] = 0  # missing data

        filled_pct = (grid == 1).sum() / ((grid == 1).sum() + (grid == 0).sum()) * 100 if ((grid == 1).sum() + (grid == 0).sum()) > 0 else 0

        cmap = mcolors.ListedColormap(["red", "green", "white"])
        norm = mcolors.BoundaryNorm([0, 1, 2, 3], cmap.N)
        ax.imshow(
            grid.reshape(days, 24),
            aspect="auto",
            cmap=cmap,
            norm=norm,
            extent=[-0.5, 23.5, days - 0.5, -0.5]
        )
        ax.set_xticks(np.arange(-0.5, 24, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, days, 1), minor=True)
        ax.grid(which="minor", linestyle=":", linewidth=0.5, alpha=0.7)
        ax.grid(which="major", visible=False)
        ax.set_title(
            f"{month_str}  ({parameter})\ncompleteness: {filled_pct:4.1f}%",
            fontsize=9
        )
        ax.set_xlabel("Hours")
        ax.set_ylabel("Day of the month")
        
        return grid.reshape(days, 24), filled_pct

    # Create calendar
    n_months = len(month_range)
    
    if n_months == 0:
        print("No data to display.")
        return None, None, None

    n_cols = int(np.ceil(np.sqrt(n_months)))
    n_rows = int(np.ceil(n_months / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows), squeeze=False)
    axes = axes.flatten()

    heatmap_data = {}
    completeness_stats = {}

    for i, m in enumerate(month_range):
        m_str = m.strftime("%Y-%m")
        m_df = df_hourly[
            (df_hourly["date"].dt.year == m.year) &
            (df_hourly["date"].dt.month == m.month)
        ]
        heatmap, completeness = _plot_month(axes[i], m_str, m_df)
        heatmap_data[m_str] = heatmap
        completeness_stats[m_str] = completeness

    for ax in axes[n_months:]:
        ax.axis("off")

    fig.suptitle(f"{station_name} – hourly completeness of {parameter}", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    return fig, heatmap_data, completeness_stats

def create_figure_s2_heatmaps(df_hourly, station_mapping):
    """Create Figure S2: Hourly PM₂.₅ data completeness heatmaps."""
    print("\n📊 CREATING FIGURE S2 - HOURLY COMPLETENESS HEATMAPS")
    print("-" * 70)
    
    all_heatmaps = {}
    all_stats = {}
    created_files = []
    
    for app_id, station_name in station_mapping.items():
        station_data = df_hourly[df_hourly['app_id'] == int(app_id)]
        
        if station_data.empty:
            print(f"⚠️ {station_name}: skipping (no data)")
            continue
        
        print(f"\n📊 Creating heatmap for {station_name}...")
        
        # Create individual heatmap for this station
        heatmap_fig, heatmap_data, completeness_stats = create_hourly_completeness_heatmap(
            station_data,
            station_name=station_name, 
            parameter="pm25_hourly"
        )
        
        if heatmap_data is not None:
            all_heatmaps[station_name] = heatmap_data
            all_stats[station_name] = completeness_stats
            
            # Save individual figure for this station
            figures_dir = Path('outputs/figures/supplementary')
            figures_dir.mkdir(exist_ok=True, parents=True)
            out_path = figures_dir / f'figure_s2_{station_name}_hourly_completeness.png'
            
            heatmap_fig.savefig(out_path, dpi=600, bbox_inches='tight')
            plt.close(heatmap_fig)
            
            created_files.append(out_path)
            print(f"✅ Heatmap saved for {station_name}: {out_path}")
        else:
            print(f"❌ Failed to create heatmap for {station_name}")
    
    print(f"\n✅ Created {len(created_files)} individual heatmap figures")
    return created_files, all_heatmaps, all_stats



def main():
    """Main data preparation function."""
    print("🚀 AIR QUALITY MONITORING DATA PREPARATION")
    print("=" * 80)
    
    # Setup environment
    station_mapping, DB_PATH = setup_environment()
    
    # Load data
    df_all = load_data(DB_PATH, station_mapping)
    if df_all is None:
        print("❌ Failed to load data. Terminating.")
        return False
    
    # Primary data cleaning
    df_clean, primary_stats = flag_outliers(df_all)
    
    # Aggregate to hourly data
    df_hourly = aggregate_to_hourly_full(df_clean, station_mapping)
    
    # Analyze PM2.5 percentile distribution
    percentile_analysis = analyze_pm25_percentiles(df_hourly, station_mapping)
    
    # Secondary outlier filtering (station thresholds)
    df_hourly_filtered, secondary_stats = apply_station_threshold_outlier_filter(df_hourly)
    
    # Create Table 2 - Outlier detection results
    outlier_table = create_outlier_detection_table(primary_stats, secondary_stats, station_mapping, df_hourly)
    
    # Create Table 3 - Data quality characteristics
    quality_table = create_data_quality_table(df_hourly_filtered, station_mapping)
    
    # Save filtered data
    df_hourly_filtered.to_excel('data/df_hourly_filtered.xlsx', index=False)
    print(f"✅ Filtered data saved: data/df_hourly_filtered.xlsx")
    
    # Prepare meteorological data
    meteo = prep_meteo()
    
    # Merge data
    print("\n🔗 DATA MERGING")
    print("-" * 40)
    df_hourly_merged = df_hourly_filtered.merge(meteo, on='date', how='left')
    df_hourly_merged = add_time_features(df_hourly_merged)
    
    # Save final file
    df_hourly_merged.to_excel('data/df_hourly_merged.xlsx', index=False)
    print(f"✅ Final data saved: data/df_hourly_merged.xlsx")
    
    # Data summary
    save_data_summary(df_hourly_merged, 'df_hourly_merged.xlsx')
    
    # Create Figure 4 - Temporal completeness and gap distribution
    figure4_path = create_figure4_completeness(df_hourly_merged, station_mapping)
    
    # Create Figure S1 - Monthly PM₂.₅ data completeness summary
    figure_s1_path = create_figure_s1_completeness(df_hourly_merged, station_mapping)
    
    # Create Figure S2 - Hourly PM₂.₅ data completeness heatmaps
    figure_s2_files, figure_s2_heatmaps, figure_s2_stats = create_figure_s2_heatmaps(df_hourly_merged, station_mapping)
    
    print(f"\n🎉 DATA PREPARATION COMPLETED SUCCESSFULLY!")
    print(f"📁 Main file: data/df_hourly_merged.xlsx")
    print(f"📁 Filtered data: data/df_hourly_filtered.xlsx")
    print(f"📊 Table 2 (Outlier Detection): outputs/tables/table2_outlier_detection_results.xlsx")
    print(f"📊 Table 3 (Data Quality): outputs/tables/table3_data_quality_characteristics.xlsx")
    print(f"📈 Figure 4 (Completeness): {figure4_path}")
    print(f"📈 Figure S1 (Completeness Summary): {figure_s1_path}")
    print(f"📈 Figure S2 (Hourly Completeness Heatmaps): {len(figure_s2_files)} files created")
    for file_path in figure_s2_files:
        print(f"   - {file_path}")
    
    return True

if __name__ == "__main__":
    success = main()
    if not success:
        exit(1) 