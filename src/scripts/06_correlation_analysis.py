#!/usr/bin/env python3
"""
Correlation Analysis: Station Characteristics and Strategy Effectiveness.
Converted from create_correlation_matrix_pearson.py

Main tasks:
1. Analysis of correlations between station characteristics and method effectiveness
2. Creation of Pearson correlation matrix with statistical significance
3. Analysis of factors affecting strategy selection
4. Generation of reports and visualizations

Usage: python 06_build_correlation_tables.py
"""

import sys
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy.stats import pearsonr, t
import warnings
warnings.filterwarnings('ignore')

# Add path to modules
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'modules'))

def setup_environment():
    """Setup environment and styles"""
    # Setup plot style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Color scheme for correlations
    colors = {
        'positive': '#2E8B57',    # Green for positive correlations
        'negative': '#FF6B6B',    # Red for negative correlations
        'neutral': '#4ECDC4',     # Teal for neutral
        'heatmap': 'RdBu_r'       # Color scheme for heatmap
    }
    
    return colors

def check_input_files():
    """Check for required input files"""
    required_files = [
        'outputs/tables/supplementary/s1_full_compression_benchmark.xlsx',
        'outputs/tables/supplementary/s2_selective_compression_benchmark.xlsx', 
        'outputs/tables/table4_compression_impact.xlsx',
        'outputs/tables/table3_data_quality_characteristics.xlsx',
        'data/df_hourly_merged.xlsx',
        'data/df_hourly_selective_70.xlsx'
    ]
    
    missing_files = []
    for file_path in required_files:
        if not Path(file_path).exists():
            missing_files.append(file_path)
    
    if missing_files:
        print("❌ Missing required files:")
        for file in missing_files:
            print(f"   - {file}")
        print("\nFirst run:")
        print("   python 03_run_full_benchmark.py")
        print("   python 04_run_filtered_benchmark.py")
        print("   python 01_prepare_data.py  # for station characteristics")
        return False
    
    return True

def load_correlation_data():
    """Load data for correlation analysis"""
    print("📊 Loading data for correlation analysis...")
    
    # Load benchmark results
    full_benchmark = pd.read_excel("outputs/tables/supplementary/s1_full_compression_benchmark.xlsx")
    selective_benchmark = pd.read_excel("outputs/tables/supplementary/s2_selective_compression_benchmark.xlsx")
    compression_impact = pd.read_excel("outputs/tables/table4_compression_impact.xlsx")
    quality_data = pd.read_excel("outputs/tables/table3_data_quality_characteristics.xlsx")
    
    # Load data for homogeneity calculation:
    # - Both full and selective compression use cleaned data (df_hourly_merged.xlsx)
    # - df_hourly_merged.xlsx contains data after primary and secondary outlier removal
    # - df_hourly_selective_70.xlsx is for selective compression strategy (70% completeness threshold)
    full_data = pd.read_excel("data/df_hourly_merged.xlsx")
    selective_data = pd.read_excel("data/df_hourly_selective_70.xlsx")
    
    print(f"✅ Full compression benchmark: {len(full_benchmark)} records")
    print(f"✅ Selective compression benchmark: {len(selective_benchmark)} records")
    print(f"✅ Compression impact data: {len(compression_impact)} records")
    print(f"✅ Quality characteristics: {len(quality_data)} records")
    print(f"✅ Full compression data: {len(full_data)} records")
    print(f"✅ Selective compression data: {len(selective_data)} records")
    
    return full_benchmark, selective_benchmark, compression_impact, quality_data, full_data, selective_data

def compute_station_characteristics(full_benchmark, selective_benchmark, compression_impact, quality_data, full_data, selective_data):
    """Compute station characteristics for correlation analysis"""
    print("\n🔧 Computing station characteristics...")
    
    def parse_mae(mae_str):
        """Parse MAE value from 'mean ± std' format"""
        if pd.isna(mae_str):
            return np.nan
        s = str(mae_str)
        if '±' in s:
            return float(s.split('±')[0].strip())
        else:
            return float(s)
    
    # Calculate PM2.5 statistics from cleaned data (df_hourly_merged.xlsx):
    # - Both full and selective compression use the same cleaned dataset
    # - df_hourly_merged.xlsx contains data after primary and secondary outlier removal
    # - This ensures homogeneity reflects the actual data quality used by algorithms
    pm25_stats = {}
    
    # Calculate statistics from cleaned data (after outlier removal)
    for station in full_data['station_name'].unique():
        station_data = full_data[full_data['station_name'] == station]['pm25_hourly'].dropna()
        if len(station_data) > 0:
            mean_pm25 = station_data.mean()
            std_pm25 = station_data.std()
            cv = std_pm25 / mean_pm25 if mean_pm25 > 0 else 0
            homogeneity = 1 / (1 + cv) if cv > 0 else 1
            
            pm25_stats[station] = {
                'mean_pm25': mean_pm25,
                'std_pm25': std_pm25,
                'homogeneity': homogeneity
            }
    
    station_stats = []
    
    # Get unique stations
    stations = set(full_benchmark['Station'].unique()) & set(selective_benchmark['Station'].unique())
    
    for station in stations:
        print(f"Processing station: {station}")
        
        # Full compression data
        full_station = full_benchmark[
            (full_benchmark['Station'] == station) & 
            (full_benchmark['Method'] == 'DynamicSeq2SeqXGB')
        ]
        
        # Selective compression data  
        selective_station = selective_benchmark[
            (selective_benchmark['Station'] == station) & 
            (selective_benchmark['Method'] == 'DynamicSeq2SeqXGB')
        ]
        
        # Compression impact data
        impact_station = compression_impact[compression_impact['Station'] == station]
        
        # Quality data
        quality_station = quality_data[quality_data['Station'] == station]
        
        if not full_station.empty and not selective_station.empty:
            # Calculate average MAE for both strategies
            full_maes = full_station['MAE'].apply(parse_mae)
            selective_maes = selective_station['MAE'].apply(parse_mae)
            
            avg_full_mae = full_maes.mean()
            avg_selective_mae = selective_maes.mean()
            
            # Improvement of full vs selective (as in target table)
            improvement_full_vs_selective = ((avg_selective_mae - avg_full_mae) / avg_selective_mae * 100) if avg_selective_mae > 0 else 0
            
            # Completeness from compression impact
            original_completeness = impact_station['Original completeness (%)'].iloc[0] if not impact_station.empty else 0
            
            # Get PM2.5 statistics from cleaned data (after outlier removal)
            # Both full and selective compression use the same cleaned dataset
            if station in pm25_stats:
                mean_pm25 = pm25_stats[station]['mean_pm25']
                std_pm25 = pm25_stats[station]['std_pm25'] 
                homogeneity = pm25_stats[station]['homogeneity']
            else:
                # Fallback to quality data
                mean_pm25 = quality_station['Mean PM₂.₅ (µg/m³)'].iloc[0] if not quality_station.empty else 0
                std_pm25 = 0
                homogeneity = 0
            
            period_days = quality_station['Period (days)'].iloc[0] if not quality_station.empty else 0
            
            # Calculate missing count and total records from completeness
            if original_completeness > 0 and period_days > 0:
                # Estimate total records (24 hours * days)
                total_records = period_days * 24
                missing_count = total_records * (100 - original_completeness) / 100
            else:
                total_records = 0
                missing_count = 0
            
            station_stats.append({
                'Station': station,
                'Improvement_Full_vs_Selective_%': improvement_full_vs_selective,
                'Full_Compression_MAE': avg_full_mae,
                'Selective_Compression_MAE': avg_selective_mae,
                'Completeness_%': original_completeness,
                'Homogeneity': homogeneity,
                'Mean_PM25': mean_pm25,
                'Std_PM25': std_pm25,
                'Missing_Count': missing_count,
                'Total_Records': total_records
            })
    
    station_characteristics = pd.DataFrame(station_stats)
    print(f"✅ Computed characteristics for {len(station_characteristics)} stations")
    
    return station_characteristics

def prepare_correlation_data(station_characteristics):
    """Prepare data for correlation analysis"""
    print("\n🔧 Preparing data for correlation analysis...")
    
    # Variables for correlation analysis (matching target Table S3)
    correlation_variables = [
        'Improvement_Full_vs_Selective_%',  # 1
        'Full_Compression_MAE',             # 2
        'Selective_Compression_MAE',        # 3
        'Completeness_%',                   # 4
        'Homogeneity',                      # 5
        'Mean_PM25',                        # 6
        'Std_PM25',                         # 7
        'Missing_Count',                    # 8
        'Total_Records'                     # 9
    ]
    
    # Filter only existing columns
    available_vars = [var for var in correlation_variables if var in station_characteristics.columns]
    
    print(f"📋 Available variables for correlation: {len(available_vars)}")
    for var in available_vars:
        print(f"   - {var}")
    
    # Create correlation data matrix
    correlation_data = station_characteristics[available_vars].copy()
    
    # Remove rows with NaN values
    correlation_data_clean = correlation_data.dropna()
    
    print(f"📊 Correlation data: {len(correlation_data_clean)} rows")
    
    return correlation_data_clean, available_vars

def create_pearson_correlation_matrix(correlation_data, variables):
    """Creates Pearson correlation matrix with statistical significance"""
    
    print("\n🔗 Creating Pearson correlation matrix with statistical significance...")
    
    # Calculate correlation matrix
    correlation_matrix = correlation_data.corr(method='pearson')
    
    # Calculate p-values matrix
    p_matrix = pd.DataFrame(index=correlation_matrix.index, columns=correlation_matrix.columns)
    
    for i in correlation_matrix.index:
        for j in correlation_matrix.columns:
            if i == j:
                p_matrix.loc[i, j] = 1.0
            else:
                # Calculate p-value for correlation
                corr_val = correlation_matrix.loc[i, j]
                n = len(correlation_data)
                if n > 2:
                    # t-statistic for Pearson correlation
                    t_stat = corr_val * np.sqrt((n - 2) / (1 - corr_val**2))
                    # p-value (two-tailed test)
                    p_val = 2 * (1 - t.cdf(abs(t_stat), n - 2))
                    p_matrix.loc[i, j] = p_val
                else:
                    p_matrix.loc[i, j] = 1.0
    
    # Create matrix with significance symbols
    significance_matrix = correlation_matrix.copy()
    
    for i in correlation_matrix.index:
        for j in correlation_matrix.columns:
            if i != j:
                corr_val = correlation_matrix.loc[i, j]
                p_val = p_matrix.loc[i, j]
                
                # Add stars based on significance level
                stars = ""
                if p_val < 0.001:
                    stars = "***"
                elif p_val < 0.01:
                    stars = "**"
                elif p_val < 0.05:
                    stars = "*"
                
                # Format value with stars
                significance_matrix.loc[i, j] = f"{corr_val:.3f}{stars}"
            else:
                significance_matrix.loc[i, j] = "1.000"
    
    return correlation_matrix, p_matrix, significance_matrix


def create_table_s3(correlation_matrix, output_dir):
    """Create Table S3: Pearson correlation matrix in the target format"""
    print("\n📋 Creating Table S3: Pearson correlation matrix...")
    
    # Variables in the order they appear in target table
    target_variables = [
        'Improvement_Full_vs_Selective_%',
        'Full_Compression_MAE', 
        'Selective_Compression_MAE',
        'Completeness_%',
        'Homogeneity',
        'Mean_PM25',
        'Std_PM25',
        'Missing_Count',
        'Total_Records'
    ]
    
    # Variable labels for the table
    variable_labels = {
        'Improvement_Full_vs_Selective_%': '1. Improvement_Full_vs_Selective_%',
        'Full_Compression_MAE': '2. Full_Compression_MAE',
        'Selective_Compression_MAE': '3. Selective_Compression_MAE', 
        'Completeness_%': '4. Completeness_%',
        'Homogeneity': '5. Homogeneity',
        'Mean_PM25': '6. Mean_PM25',
        'Std_PM25': '7. Std_PM25',
        'Missing_Count': '8. Missing_Count',
        'Total_Records': '9. Total_Records'
    }
    
    # Filter available variables
    available_variables = [var for var in target_variables if var in correlation_matrix.columns]
    
    # Create subset of correlation matrix
    table_s3_matrix = correlation_matrix.loc[available_variables, available_variables].copy()
    
    # Round to 3 decimal places
    table_s3_matrix = table_s3_matrix.round(3)
    
    # Rename index and columns with labels
    new_labels = [variable_labels.get(var, var) for var in available_variables]
    table_s3_matrix.index = new_labels
    table_s3_matrix.columns = range(1, len(available_variables) + 1)
    
    # Save as Excel with proper formatting
    table_s3_file = output_dir / 'table_s3_pearson_correlation_matrix.xlsx'
    table_s3_matrix.to_excel(table_s3_file)
    
    print(f"✅ Table S3 saved: {table_s3_file}")
    
    # Also save as CSV for easier viewing
    table_s3_csv = output_dir / 'table_s3_pearson_correlation_matrix.csv'
    table_s3_matrix.to_csv(table_s3_csv)
    
    print(f"✅ Table S3 (CSV) saved: {table_s3_csv}")
    
    return table_s3_matrix

def create_correlation_visualizations(correlation_matrix, p_matrix, significance_matrix, colors, output_dir):
    """Create correlation analysis visualizations"""
    print("\n🎨 Creating correlation analysis visualizations...")
    
    # 1. Correlation matrix heatmap
    plt.figure(figsize=(14, 12))
    
    # Settings for beautiful display
    mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
    
    # Create heatmap with numerical values
    sns.heatmap(correlation_matrix, 
                mask=mask,
                annot=significance_matrix, 
                cmap=colors['heatmap'], 
                center=0,
                square=True,
                fmt='',
                cbar_kws={"shrink": .8},
                linewidths=0.5,
                annot_kws={'size': 9},
                vmin=-1, vmax=1)
    
    plt.title('Pearson Correlation Matrix\nStation Characteristics and Strategy Effectiveness\n* p<0.05, ** p<0.01, *** p<0.001', 
              fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    
    plt.savefig(output_dir / 'correlation_matrix_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Correlation matrix heatmap saved")
    
    # 2. Significant correlations plot
    create_significant_correlations_plot(correlation_matrix, p_matrix, colors, output_dir)
    
    # 3. Improvement correlations plot
    create_improvement_correlations_plot(correlation_matrix, colors, output_dir)

def create_significant_correlations_plot(correlation_matrix, p_matrix, colors, output_dir):
    """Create significant correlations plot"""
    
    # Find significant correlations
    significant_correlations = []
    
    for i in range(len(correlation_matrix.columns)):
        for j in range(i+1, len(correlation_matrix.columns)):
            corr_val = correlation_matrix.iloc[i, j]
            p_val = p_matrix.iloc[i, j]
            var1 = correlation_matrix.columns[i]
            var2 = correlation_matrix.columns[j]
            
            if p_val < 0.05:  # Statistically significant
                significant_correlations.append({
                    'Variable1': var1,
                    'Variable2': var2,
                    'Correlation': corr_val,
                    'P_Value': p_val,
                    'Abs_Correlation': abs(corr_val)
                })
    
    if significant_correlations:
        # Sort by absolute correlation value
        significant_correlations.sort(key=lambda x: x['Abs_Correlation'], reverse=True)
        
        # Create plot
        fig, ax = plt.subplots(figsize=(12, 8))
        
        variables = []
        correlations = []
        colors_bars = []
        
        for corr in significant_correlations[:10]:  # Top-10
            var_pair = f"{corr['Variable1']}\n↔\n{corr['Variable2']}"
            variables.append(var_pair)
            correlations.append(corr['Correlation'])
            colors_bars.append(colors['positive'] if corr['Correlation'] > 0 else colors['negative'])
        
        bars = ax.barh(variables, correlations, color=colors_bars, alpha=0.7)
        ax.axvline(x=0, color='black', linestyle='--', alpha=0.5)
        ax.set_xlabel('Correlation Coefficient')
        ax.set_title('Top Significant Correlations (p < 0.05)')
        ax.grid(True, alpha=0.3)
        
        # Add values to bars
        for bar, corr in zip(bars, correlations):
            width = bar.get_width()
            ax.text(width + (0.01 if width > 0 else -0.01), bar.get_y() + bar.get_height()/2,
                   f'{corr:.3f}', ha='left' if width > 0 else 'right', va='center', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(output_dir / 'significant_correlations.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✅ Significant correlations plot saved")

def create_improvement_correlations_plot(correlation_matrix, colors, output_dir):
    """Create plot of correlations with improvement"""
    
    if 'Improvement_Full_vs_Selective_%' not in correlation_matrix.columns:
        print("⚠️  Variable 'Improvement_Full_vs_Selective_%' not found in data")
        return
    
    # Get correlations with improvement
    improvement_correlations = correlation_matrix['Improvement_Full_vs_Selective_%'].drop('Improvement_Full_vs_Selective_%')
    
    # Sort by absolute value
    sorted_correlations = improvement_correlations.sort_values(key=abs, ascending=True)
    
    # Create plot
    fig, ax = plt.subplots(figsize=(10, 8))
    
    variables = sorted_correlations.index
    correlations = sorted_correlations.values
    colors_bars = [colors['positive'] if x > 0 else colors['negative'] for x in correlations]
    
    bars = ax.barh(variables, correlations, color=colors_bars, alpha=0.7)
    ax.axvline(x=0, color='black', linestyle='--', alpha=0.5)
    ax.set_xlabel('Correlation with Improvement (%)')
    ax.set_title('Correlations with Strategy Improvement')
    ax.grid(True, alpha=0.3)
    
    # Add values to bars
    for bar, corr in zip(bars, correlations):
        width = bar.get_width()
        ax.text(width + (0.01 if width > 0 else -0.01), bar.get_y() + bar.get_height()/2,
               f'{corr:.3f}', ha='left' if width > 0 else 'right', va='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'improvement_correlations.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Improvement correlations plot saved")

def analyze_significant_correlations(correlation_matrix, p_matrix, variables):
    """Analyzes significant correlations with statistical significance"""
    
    print("\n📊 ANALYSIS OF SIGNIFICANT CORRELATIONS")
    print("="*60)
    
    # Find correlations by strength and significance
    strong_correlations = []
    moderate_correlations = []
    weak_correlations = []
    significant_correlations = []
    
    for i in range(len(correlation_matrix.columns)):
        for j in range(i+1, len(correlation_matrix.columns)):
            corr_val = correlation_matrix.iloc[i, j]
            p_val = p_matrix.iloc[i, j]
            var1 = correlation_matrix.columns[i]
            var2 = correlation_matrix.columns[j]
            
            # Determine significance level
            significance = ""
            if p_val < 0.001:
                significance = "***"
            elif p_val < 0.01:
                significance = "**"
            elif p_val < 0.05:
                significance = "*"
            
            correlation_info = {
                'Variable1': var1,
                'Variable2': var2,
                'Correlation': corr_val,
                'P_Value': p_val,
                'Significance': significance,
                'Abs_Correlation': abs(corr_val)
            }
            
            # Group by correlation strength
            if abs(corr_val) > 0.7:
                strong_correlations.append(correlation_info)
            elif abs(corr_val) > 0.5:
                moderate_correlations.append(correlation_info)
            elif abs(corr_val) > 0.3:
                weak_correlations.append(correlation_info)
            
            # Group by statistical significance
            if p_val < 0.05:
                significant_correlations.append(correlation_info)
    
    # Sort by absolute correlation value
    strong_correlations.sort(key=lambda x: x['Abs_Correlation'], reverse=True)
    moderate_correlations.sort(key=lambda x: x['Abs_Correlation'], reverse=True)
    weak_correlations.sort(key=lambda x: x['Abs_Correlation'], reverse=True)
    significant_correlations.sort(key=lambda x: x['P_Value'])
    
    # Output results
    print("🔗 STATISTICALLY SIGNIFICANT CORRELATIONS (p < 0.05):")
    if significant_correlations:
        for corr in significant_correlations:
            direction = "positive" if corr['Correlation'] > 0 else "negative"
            print(f"   {corr['Variable1']} ↔ {corr['Variable2']}: r = {corr['Correlation']:.3f} {corr['Significance']} (p = {corr['P_Value']:.3f}, {direction})")
    else:
        print("   No statistically significant correlations found")
    
    print("\n🔗 STRONG CORRELATIONS (|r| > 0.7):")
    if strong_correlations:
        for corr in strong_correlations:
            direction = "positive" if corr['Correlation'] > 0 else "negative"
            print(f"   {corr['Variable1']} ↔ {corr['Variable2']}: r = {corr['Correlation']:.3f} {corr['Significance']} (p = {corr['P_Value']:.3f}, {direction})")
    else:
        print("   No strong correlations found")
    
    return strong_correlations, moderate_correlations, weak_correlations, significant_correlations

def analyze_strategy_preferences(correlation_matrix):
    """Analyzes correlations with strategy preferences"""
    
    print("\n🎯 ANALYSIS OF CORRELATIONS WITH STRATEGY PREFERENCES")
    print("="*60)
    
    # Look for variables related to strategy preferences
    strategy_vars = ['Improvement_%', 'Full_Better']
    available_strategy_vars = [var for var in strategy_vars if var in correlation_matrix.columns]
    
    if not available_strategy_vars:
        print("❌ No strategy preference variables found")
        return
    
    print("📊 Correlations with strategy preferences:")
    
    for strategy_var in available_strategy_vars:
        if strategy_var in correlation_matrix.columns:
            print(f"\n🎯 {strategy_var}:")
            
            # Get correlations with this variable
            strategy_correlations = correlation_matrix[strategy_var].drop(strategy_var)
            
            # Sort by absolute value
            sorted_correlations = strategy_correlations.sort_values(key=abs, ascending=False)
            
            # Output top-5 correlations
            for var, corr_val in sorted_correlations.head(5).items():
                if not pd.isna(corr_val):
                    direction = "positive" if corr_val > 0 else "negative"
                    strength = "strong" if abs(corr_val) > 0.5 else "moderate" if abs(corr_val) > 0.3 else "weak"
                    print(f"   {var}: r = {corr_val:.3f} ({direction}, {strength})")

def save_correlation_results(correlation_matrix, p_matrix, station_characteristics, 
                           strong_corr, moderate_corr, weak_corr, significant_corr):
    """Save correlation analysis results according to technical plan"""
    
    print("\n💾 Saving correlation analysis results...")
    
    # Create output directory according to technical plan
    output_dir = Path('outputs/tables/supplementary')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save formatted correlation matrix as s3_correlation_matrix.xlsx
    save_formatted_correlation_matrix(correlation_matrix, p_matrix, output_dir)
    
    # Save p-values matrix
    p_matrix.to_excel(output_dir / 'correlation_p_values.xlsx')
    print(f"✅ P-values matrix saved: {output_dir / 'correlation_p_values.xlsx'}")
    
    # Save station characteristics
    station_characteristics.to_excel(output_dir / 'station_characteristics.xlsx', index=False)
    print(f"✅ Station characteristics saved: {output_dir / 'station_characteristics.xlsx'}")
    
    # Save significant correlations
    if significant_corr:
        significant_df = pd.DataFrame(significant_corr)
        significant_df.to_excel(output_dir / 'significant_correlations.xlsx', index=False)
        print(f"✅ Significant correlations saved: {output_dir / 'significant_correlations.xlsx'}")
    
    return output_dir

def save_formatted_correlation_matrix(correlation_matrix, p_matrix, output_dir):
    """Save correlation matrix with proper formatting"""
    from openpyxl import Workbook
    from openpyxl.styles import Font
    
    # Round correlation matrix to 3 decimal places
    corr_rounded = correlation_matrix.round(3)
    
    # Create workbook and worksheet
    wb = Workbook()
    ws = wb.active
    ws.title = "Correlation Matrix"
    
    # Write headers
    ws.cell(row=1, column=1, value="Variable")
    for col_idx, col_name in enumerate(corr_rounded.columns, start=2):
        ws.cell(row=1, column=col_idx, value=col_name)
    
    # Write data with formatting
    for row_idx, row_name in enumerate(corr_rounded.index, start=2):
        # Write row header
        ws.cell(row=row_idx, column=1, value=row_name)
        
        for col_idx, col_name in enumerate(corr_rounded.columns, start=2):
            corr_val = corr_rounded.loc[row_name, col_name]
            p_val = p_matrix.loc[row_name, col_name]
            
            cell = ws.cell(row=row_idx, column=col_idx, value=corr_val)
            
            # Apply formatting based on correlation strength and significance
            font = Font()
            
            # Strong correlations (|r| > 0.7) - bold
            if abs(corr_val) > 0.7 and row_name != col_name:
                font.bold = True
            
            # Statistically significant (p < 0.05) - italic
            if p_val < 0.05 and row_name != col_name:
                font.italic = True
            
            # Apply both if both conditions are met
            if abs(corr_val) > 0.7 and p_val < 0.05 and row_name != col_name:
                font.bold = True
                font.italic = True
            
            cell.font = font
    
    # Save the formatted file
    output_file = output_dir / 's3_correlation_matrix.xlsx'
    wb.save(output_file)
    print(f"✅ Formatted correlation matrix saved: {output_file}")
    
    return output_file

def generate_correlation_report(correlation_matrix, p_matrix, significant_corr, output_dir):
    """Generate correlation analysis report"""
    print("\n📋 Generating correlation analysis report...")
    
    # Calculate correlation values for the report
    try:
        completeness_corr = f"{correlation_matrix.loc['Improvement_Full_vs_Selective_%', 'Completeness_%']:.3f}"
    except (KeyError, IndexError):
        completeness_corr = "N/A"
    
    try:
        mean_pm25_corr = f"{correlation_matrix.loc['Improvement_Full_vs_Selective_%', 'Mean_PM25']:.3f}"
    except (KeyError, IndexError):
        mean_pm25_corr = "N/A"
    
    try:
        total_records_corr = f"{correlation_matrix.loc['Improvement_Full_vs_Selective_%', 'Total_Records']:.3f}"
    except (KeyError, IndexError):
        total_records_corr = "N/A"
    
    report_content = f"""# Correlation Analysis: Station Characteristics and Strategy Effectiveness

## Overview
This report presents the results of Pearson correlation analysis between characteristics 
of air monitoring stations and the effectiveness of gap-filling strategies.

## Methodology
- **Method**: Pearson Correlation
- **Significance levels**: * p<0.05, ** p<0.01, *** p<0.001
- **Number of stations**: {len(correlation_matrix)}
- **Number of variables**: {len(correlation_matrix.columns)}

## Analyzed Variables

### Target Variables:
- `Improvement_%` - improvement from using full data (%)
- `Avg_Full_MAE` - average MAE on full data
- `Avg_Filtered_MAE` - average MAE on filtered data
- `Full_Better` - binary variable (1 = full data better)

### Station Characteristics:
- `Completeness_%` - data completeness (%)
- `Missing_Count` - number of missing values
- `Total_Records` - total number of records
- `MAE_Variability` - MAE variability across gap lengths
- `MAE_Trend` - MAE trend from short to long gaps

## Key Results

### Statistically Significant Correlations (p < 0.05)
"""
    
    if significant_corr:
        for corr in significant_corr:
            direction = "positive" if corr['Correlation'] > 0 else "negative"
            report_content += f"- **{corr['Variable1']} ↔ {corr['Variable2']}**: r = {corr['Correlation']:.3f} {corr['Significance']} (p = {corr['P_Value']:.3f}, {direction})\n"
    else:
        report_content += "- No statistically significant correlations found\n"
    
    report_content += f"""
### Strong Correlations (|r| > 0.7)
"""
    
    strong_corr_filtered = [corr for corr in significant_corr if abs(corr['Correlation']) > 0.7]
    if strong_corr_filtered:
        for corr in strong_corr_filtered:
            direction = "positive" if corr['Correlation'] > 0 else "negative"
            report_content += f"- **{corr['Variable1']} ↔ {corr['Variable2']}**: r = {corr['Correlation']:.3f} {corr['Significance']} (p = {corr['P_Value']:.3f}, {direction})\n"
    else:
        report_content += "- No strong correlations found\n"
    
    # Analysis of correlations with improvement
    if 'Improvement_Full_vs_Selective_%' in correlation_matrix.columns:
        improvement_correlations = correlation_matrix['Improvement_Full_vs_Selective_%'].drop('Improvement_Full_vs_Selective_%')
        top_improvement = improvement_correlations.sort_values(key=abs, ascending=False).head(3)
        
        report_content += f"""
### Top-3 Correlations with Strategy Improvement
"""
        for var, corr_val in top_improvement.items():
            if not pd.isna(corr_val):
                direction = "positive" if corr_val > 0 else "negative"
                strength = "strong" if abs(corr_val) > 0.5 else "moderate" if abs(corr_val) > 0.3 else "weak"
                report_content += f"- **{var}**: r = {corr_val:.3f} ({direction}, {strength})\n"
    
    report_content += f"""
## Practical Conclusions

### Factors Affecting Strategy Selection:

1. **Completeness**: {completeness_corr}
2. **Mean PM2.5**: {mean_pm25_corr}
3. **Total Records**: {total_records_corr}

## Output Files
- **Correlation matrix**: {output_dir / 's3_correlation_matrix.xlsx'}
- **P-values**: {output_dir / 'correlation_p_values.xlsx'}
- **Station characteristics**: {output_dir / 'station_characteristics.xlsx'}
- **Significant correlations**: {output_dir / 'significant_correlations.xlsx'}
- **Visualizations**: outputs/figures/supplementary/

## Conclusion
Correlation analysis revealed key factors affecting the effectiveness of gap-filling strategies.
The obtained results can be used for developing adaptive strategy selection algorithms.
"""
    
    # Save report
    report_file = output_dir / 'correlation_analysis_report.md'
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write(report_content)
    
    print(f"✅ Correlation analysis report saved: {report_file}")

def main():
    """Main function"""
    print("🔗 CORRELATION ANALYSIS: Station Characteristics and Strategy Effectiveness")
    print("="*80)
    
    # Setup environment
    colors = setup_environment()
    
    # Check input files
    if not check_input_files():
        return False
    
    # Load data
    full_benchmark, selective_benchmark, compression_impact, quality_data, full_data, selective_data = load_correlation_data()
    
    # Compute station characteristics
    station_characteristics = compute_station_characteristics(full_benchmark, selective_benchmark, compression_impact, quality_data, full_data, selective_data)
    
    if station_characteristics.empty:
        print("❌ Failed to compute station characteristics")
        return False
    
    # Prepare data for correlation
    correlation_data, variables = prepare_correlation_data(station_characteristics)
    
    if correlation_data.empty:
        print("❌ No data for correlation analysis")
        return False
    
    # Create correlation matrix
    correlation_matrix, p_matrix, significance_matrix = create_pearson_correlation_matrix(correlation_data, variables)
    
    # Create output directories according to technical plan
    output_dir = Path('outputs/figures/supplementary')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results_dir = Path('outputs/tables')
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Create Table S3: Pearson correlation matrix
    table_s3_matrix = create_table_s3(correlation_matrix, results_dir)
    
    # Create visualizations
    create_correlation_visualizations(correlation_matrix, p_matrix, significance_matrix, colors, output_dir)
    
    # Analyze significant correlations
    strong_corr, moderate_corr, weak_corr, significant_corr = analyze_significant_correlations(
        correlation_matrix, p_matrix, variables
    )
    
    # Analyze strategy preferences
    analyze_strategy_preferences(correlation_matrix)
    
    # Save results
    results_dir = save_correlation_results(
        correlation_matrix, p_matrix, station_characteristics,
        strong_corr, moderate_corr, weak_corr, significant_corr
    )
    
    # Generate report
    generate_correlation_report(correlation_matrix, p_matrix, significant_corr, results_dir)
    
    print("\n🎉 CORRELATION ANALYSIS COMPLETED!")
    print("="*50)
    print("📁 Created files:")
    print(f"   📊 {results_dir / 'table_s3_pearson_correlation_matrix.xlsx'}")
    print(f"   📊 {Path('outputs/tables/supplementary') / 's3_correlation_matrix.xlsx'}")
    print(f"   📊 {Path('outputs/tables/supplementary') / 'correlation_p_values.xlsx'}")
    print(f"   📊 {Path('outputs/tables/supplementary') / 'station_characteristics.xlsx'}")
    print(f"   📊 {Path('outputs/tables/supplementary') / 'significant_correlations.xlsx'}")
    print(f"   📋 {Path('outputs/tables/supplementary') / 'correlation_analysis_report.md'}")
    print(f"   🎨 {output_dir}/")
    print(f"\n📈 Key findings:")
    print(f"   - Found {len(significant_corr)} statistically significant correlations")
    print(f"   - {len(strong_corr)} strong correlations (|r| > 0.7)")
    print(f"   - Factor influence analysis completed")
    
    return True

if __name__ == "__main__":
    success = main()
    if not success:
        exit(1) 