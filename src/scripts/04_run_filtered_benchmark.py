#!/usr/bin/env python3
"""
Selective compression benchmarking for DynamicSeq2SeqXGB (70% threshold).

Policy:
- English-only outputs (logs, figure labels, table headers).
- DO NOT train by default. Load pre-trained models from models/selective_compression/.
- Synthetic gap generation and baselines are evaluated consistently across runs.

Usage: python 05_run_filtered_benchmark.py
"""

import sys
import os
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
import joblib
import time

# Добавляем путь к модулям
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'modules'))

from dynamic_model_module import (
    DynamicSeq2SeqXGBTester,
    test_synthetic_gaps_corrected,
    test_baseline_methods_on_synthetic_gaps,
    evaluate_model,
)
from figure_generator import create_figure5_from_summary

def setup_environment():
    """Настройка окружения и параметров"""
    # Параметры
    multi_feature_cols = ['Ff', 'DD', 'air_temperature', 'air_humidity', 'hour', 'season']
    
    station_mapping = {
        '16098828': 'app_center',
        '16101230': 'app_2pavlodar', 
        '16101231': 'app_pspu',
        '16101232': 'app_metallurg',
        '16101233': 'app_zaton'
    }
    
    return multi_feature_cols, station_mapping

def check_filtered_data():
    """Check for selective compression data (70% completeness threshold)"""
    filtered_data_path = Path("data/df_hourly_selective_70.xlsx")
    if not filtered_data_path.exists():
        print(f"❌ Selective compression data not found: {filtered_data_path}")
        print("   Please run selective compression first: python 02_run_filtering.py")
        return False
    return True

def load_and_preprocess_filtered_data(file_path, time_column="date", target_column="pm25_hourly", feature_cols=None, app_id=None):
    """
    Загрузка и предобработка ОТФИЛЬТРОВАННЫХ данных.
    КЛЮЧЕВОЕ ОТЛИЧИЕ: НЕ реконструируем временной ряд, используем только имеющиеся данные.
    """
    print(f"🔄 Loading filtered data from {file_path}")
    
    # Загрузка данных
    file_ext = os.path.splitext(file_path)[1]
    if file_ext == '.xlsx':
        df_full = pd.read_excel(file_path)
        if app_id is not None and 'app_id' in df_full.columns:
            df = df_full[df_full['app_id'] == int(app_id)].copy()
        else:
            df = df_full.copy()
    else:
        df = pd.read_csv(file_path)
    
    print(f"✅ Loaded {len(df)} records for station {app_id}")
    
    # Преобразование времени
    df[time_column] = pd.to_datetime(df[time_column])
    
    # Добавление временных признаков
    if 'hour' not in df.columns:
        df['hour'] = df[time_column].dt.hour
    if 'season' not in df.columns:
        df['season'] = (df[time_column].dt.month % 12 // 3).astype(int)
    
    # Определение колонок для обучения
    if feature_cols is None:
        numeric_cols = [target_column]
    else:
        numeric_cols = [target_column] + feature_cols
    
    numeric_cols = [col for col in numeric_cols if col in df.columns]
    print(f"📊 Using features: {numeric_cols}")
    
    # КЛЮЧЕВОЕ ОТЛИЧИЕ: НЕ реконструируем временной ряд!
    # Используем только имеющиеся данные, сортированные по времени
    df_sorted = df.sort_values(time_column).reset_index(drop=True)
    
    # Удаляем только строки с NaN в целевых колонках (для обучения нужны цельные участки)
    df_cleaned = df_sorted[numeric_cols].dropna()
    original_indices = df_sorted[numeric_cols].dropna().index
    
    print(f"🧹 Removed {len(df_sorted) - len(df_cleaned)} rows with NaN from {len(df_sorted)}")
    print(f"📈 Available for training: {len(df_cleaned)} complete records")
    
    # Масштабирование данных
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(df_cleaned)
    
    # Возвращаем полный датафрейм (с NaN) для заполнения реальных пропусков
    return df_sorted, data_scaled, scaler, numeric_cols, original_indices

def process_station(app_id, station_name, feature_cols, gap_lengths=None, n_runs=10, missing_fraction=0.05):
    """Evaluate one station on FILTERED data using pre-trained model (no training)."""
    if gap_lengths is None:
        gap_lengths = [5, 12, 24, 48, 72]
    print(f"\n🔧 Running corrected algorithm for {station_name}")
    print("="*80)
    print("Notes:")
    print("✅ Synthetic gaps on dense data")
    print("✅ Identical masks across methods")
    print("✅ Filtered dataset (70% threshold)")
    print("="*80)

    try:
        print(f"\n📊 Loading SELECTIVE COMPRESSION data for {station_name} (ID: {app_id})")
        filtered_data_path = "data/df_hourly_selective_70.xlsx"
        df_full_multi, data_scaled_multi, scaler_multi, numeric_cols_multi, clean_indices = load_and_preprocess_filtered_data(
            filtered_data_path,
            target_column="pm25_hourly",
            feature_cols=feature_cols,
            app_id=int(app_id)
        )

        print(f"✅ Filtered data loaded:")
        print(f"   - Full series rows: {len(df_full_multi)}")
        print(f"   - Dense rows: {len(data_scaled_multi)}")
        print(f"   - Dropped NaN rows: {len(df_full_multi) - len(data_scaled_multi)}")
        print(f"   - Features: {numeric_cols_multi}")

        feature_indices = list(range(len(numeric_cols_multi)))
        tester_corrected = DynamicSeq2SeqXGBTester(
            df_full_multi, data_scaled_multi, scaler_multi, feature_cols=feature_indices
        )

        output_dir = f"outputs/figures/supplementary/{station_name}_filtered"
        model_path = Path("models/selective_compression") / f"{station_name}_filtered_70_multiseq2seq_xgb_model.joblib"
        if not model_path.exists():
            print(f"❌ Missing pre-trained model: {model_path}")
            return None, None, None
        model = joblib.load(model_path)

        tester_corrected.baseline_results = {}
        tester_corrected.results = {}
        tester_corrected.predictions = {}
        for gap_length in gap_lengths:
            print(f"Testing on gap length {gap_length}...")
            metrics_runs = []
            all_true_runs, all_pred_runs, run_times = [], [], []
            baseline_metrics_runs = {m: [] for m in ['Forward Fill','Backward Fill','Linear Interpolation','Rolling Mean']}
            for run in range(n_runs):
                t0 = time.time()
                all_true, all_pred = test_synthetic_gaps_corrected(
                    model, data_scaled_multi, gap_length, scaler_multi,
                    tester_corrected.pre_context_length, tester_corrected.post_context_length,
                    tester_corrected.feature_cols, missing_fraction=missing_fraction, random_state=run
                )
                metrics = evaluate_model(all_true, all_pred)
                metrics_runs.append(metrics)
                all_true_runs.append(all_true)
                all_pred_runs.append(all_pred)
                baselines = test_baseline_methods_on_synthetic_gaps(
                    data_scaled_multi, gap_length, scaler_multi, tester_corrected.feature_cols,
                    missing_fraction=missing_fraction, random_state=run
                )
                for method_name, method_metrics in baselines.items():
                    baseline_metrics_runs[method_name].append([
                        method_metrics['MAE'], method_metrics['RMSE'], method_metrics['R2'], method_metrics['MAPE']
                    ])
                run_times.append(time.time() - t0)

            metrics_array = np.array(metrics_runs)
            tester_corrected.results[gap_length] = {
                "MAE": {"mean": float(np.mean(metrics_array[:, 0])), "std": float(np.std(metrics_array[:, 0]))},
                "RMSE": {"mean": float(np.mean(metrics_array[:, 1])), "std": float(np.std(metrics_array[:, 1]))},
                "R2": {"mean": float(np.mean(metrics_array[:, 2])), "std": float(np.std(metrics_array[:, 2]))},
                "MAPE": {"mean": float(np.mean(metrics_array[:, 3])), "std": float(np.std(metrics_array[:, 3]))},
                "run_times": run_times,
                "total_time": float(sum(run_times)),
            }
            tester_corrected.predictions[gap_length] = {
                "all_true": np.concatenate(all_true_runs),
                "all_pred": np.concatenate(all_pred_runs),
            }
            tester_corrected.baseline_results[gap_length] = {}
            for method_name, method_runs in baseline_metrics_runs.items():
                if method_runs:
                    method_array = np.array(method_runs)
                    tester_corrected.baseline_results[gap_length][method_name] = {
                        "MAE": {"mean": float(np.mean(method_array[:, 0])), "std": float(np.std(method_array[:, 0]))},
                        "RMSE": {"mean": float(np.mean(method_array[:, 1])), "std": float(np.std(method_array[:, 1]))},
                        "R2": {"mean": float(np.mean(method_array[:, 2])), "std": float(np.std(method_array[:, 2]))},
                        "MAPE": {"mean": float(np.mean(method_array[:, 3])), "std": float(np.std(method_array[:, 3]))},
                    }

        print(f"\n📈 Summarizing results...")
        metrics_df, comparison_df = tester_corrected.summarize_results(
            visualize=True,
            output_dir=output_dir
        )
        if comparison_df is not None:
            comparison_df['Station'] = station_name

        print(f"\n🎯 Completed for {station_name}!")
        print("="*80)
        print("📁 Outputs:")
        print(f"   📊 {output_dir}/methods_comparison.xlsx")
        print(f"   📊 {output_dir}/benchmark_metrics.xlsx")
        print(f"   🖼️  {output_dir}/scatter_gap_*\\.png")
        print(f"   🤖 {model_path}")
        print("="*80)

        return tester_corrected, metrics_df, comparison_df

    except Exception as e:
        print(f"❌ ERROR for station {station_name}: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None

def create_summary_table(all_results):
    """Create a summary table across all stations for selective compression."""
    
    print(f"\n📊 Building summary table (selective)")
    print("="*80)
    
    summary_data = []
    
    for station_name, results in all_results.items():
        print(f"🔍 Processing {station_name}...")
        
        if 'comparison_df' in results and results['comparison_df'] is not None:
            comparison_df = results['comparison_df']
            
            # Extract DynamicSeq2SeqXGB rows
            xgb_results = comparison_df[comparison_df['Method'] == 'DynamicSeq2SeqXGB'].copy()
            
            # Extract best baseline rows
            baseline_results = comparison_df[comparison_df['Method'] != 'DynamicSeq2SeqXGB'].copy()
            
            for gap_length in xgb_results['Gap Length (h)'].unique():
                xgb_gap = xgb_results[xgb_results['Gap Length (h)'] == gap_length]
                baseline_gap = baseline_results[baseline_results['Gap Length (h)'] == gap_length]
                
                if not xgb_gap.empty and not baseline_gap.empty:
                    # Best baseline by minimum MAE
                    baseline_gap_copy = baseline_gap.copy()
                    baseline_gap_copy['MAE_mean'] = baseline_gap_copy['MAE'].str.extract(r'(\d+\.?\d*)').astype(float)
                    best_baseline = baseline_gap_copy.loc[baseline_gap_copy['MAE_mean'].idxmin()]
                    
                    xgb_mae = xgb_gap['MAE'].iloc[0]
                    best_baseline_mae = best_baseline['MAE']
                    best_baseline_method = best_baseline['Method']
                    
                    # Compute improvement
                    xgb_mae_val = float(xgb_mae.split(' ± ')[0])
                    baseline_mae_val = float(best_baseline_mae.split(' ± ')[0])
                    improvement = ((baseline_mae_val - xgb_mae_val) / baseline_mae_val) * 100
                    
                    summary_data.append({
                        'Station': station_name,
                        'Gap_Length': gap_length,
                        'DynamicSeq2SeqXGB_MAE': xgb_mae,
                        'Best_Baseline_MAE': best_baseline_mae,
                        'Best_Baseline_Method': best_baseline_method,
                        'Improvement_%': improvement
                    })
            
            print(f"   ✅ Processed {len(xgb_results)} rows for {station_name}")
        else:
            print(f"   ❌ No comparison data for {station_name}")
    
    if summary_data:
        summary_table = pd.DataFrame(summary_data)
        
        # Save summary (selective)
        output_dir = "outputs/tables"
        os.makedirs(output_dir, exist_ok=True)
        
        # Summary files not saved per requirements
        
        print(f"\n💾 Summary table created (not saved per requirements)")
        
        # Print to console
        print(f"\n📋 SUMMARY TABLE (70% threshold):")
        print("="*100)
        print(summary_table.to_string(index=False))
        
        # Stats
        print(f"\n📊 STATS:")
        print(f"   Stations: {len(summary_table['Station'].unique())}")
        print(f"   Tests: {len(summary_table)}")
        print(f"   Mean improvement: {summary_table['Improvement_%'].mean():.1f}%")
        print(f"   Min improvement: {summary_table['Improvement_%'].min():.1f}%")
        print(f"   Max improvement: {summary_table['Improvement_%'].max():.1f}%")
        
        # Best by station
        print(f"\n🏆 BEST BY STATION:")
        for station in summary_table['Station'].unique():
            station_data = summary_table[summary_table['Station'] == station]
            best_improvement = station_data['Improvement_%'].max()
            best_gap = station_data.loc[station_data['Improvement_%'].idxmax(), 'Gap_Length']
            print(f"   {station}: {best_improvement:.1f}% at gap {best_gap}h")
        
        return summary_table
    else:
        print("❌ No data to build summary table")
        return None


def rebuild_consistent_reports(all_results: dict) -> None:
    """Build consistent selective reports from combined methods table (70%)."""
    from pathlib import Path
    import numpy as np
    import pandas as pd

    out_dir = Path('outputs/tables')
    out_dir.mkdir(exist_ok=True)

    # Build combined methods table
    comparison_tables = []
    for st, payload in all_results.items():
        cdf = payload.get('comparison_df') if isinstance(payload, dict) else None
        if cdf is not None:
            comparison_tables.append(cdf)
    if not comparison_tables:
        print("❌ No comparison_df to build combined table (filtered_70)")
        return

    combined = pd.concat(comparison_tables, ignore_index=True)
    # Save to supplementary folder for script 06_create_figure5_baseline_comparison.py
    Path('outputs/tables/supplementary').mkdir(parents=True, exist_ok=True)
    combined.to_excel(out_dir / 'supplementary' / 's2_selective_compression_benchmark.xlsx', index=False)
    print(f"✅ Methods comparison saved: {out_dir / 'supplementary' / 's2_selective_compression_benchmark.xlsx'}")

    # Summaries
    def parse_mean(val: str) -> float:
        s = str(val)
        if '±' in s:
            s = s.split('±')[0].strip()
        try:
            return float(s)
        except Exception:
            return float('nan')
    
    def format_mae_with_std(mae_str: str) -> str:
        """Format MAE string to round both mean and std to 2 decimal places"""
        if '±' in mae_str:
            parts = mae_str.split('±')
            mean_val = float(parts[0].strip())
            std_val = float(parts[1].strip())
            return f"{mean_val:.2f} ± {std_val:.2f}"
        else:
            try:
                val = float(mae_str)
                return f"{val:.2f}"
            except:
                return mae_str

    baseline_methods = {
        'Linear Interpolation',
        'Forward Fill',
        'Backward Fill',
        'Rolling Mean',
    }

    rows_with_errors = []
    rows_means = []
    cc = combined.copy()
    cc.columns = [str(c).strip() for c in cc.columns]
    if not {'Station', 'Gap Length (h)', 'Method', 'MAE'}.issubset(cc.columns):
        print("❌ Missing required columns in combined filtered_70 table")
        return

    for (station, gap), grp in cc.groupby(['Station', 'Gap Length (h)']):
        dyn = grp[grp['Method'] == 'DynamicSeq2SeqXGB']
        if dyn.empty:
            continue
        dyn_mae_str = str(dyn.iloc[0]['MAE'])
        dyn_mae_mean = parse_mean(dyn_mae_str)

        base_grp = grp[grp['Method'].isin(baseline_methods)].copy()
        if base_grp.empty:
            continue
        base_grp['MAE_mean'] = base_grp['MAE'].apply(parse_mean)
        best_idx = base_grp['MAE_mean'].idxmin()
        best = base_grp.loc[best_idx]
        best_name = str(best['Method'])
        best_mae_str = str(best['MAE'])
        best_mae_mean = float(best['MAE_mean'])

        improvement = (best_mae_mean - dyn_mae_mean) / best_mae_mean * 100.0 if best_mae_mean > 0 else float('nan')

        rows_with_errors.append({
            'Station': station,
            'Gap_Length': int(gap),
            'DynamicSeq2SeqXGB_MAE': format_mae_with_std(dyn_mae_str),
            'Best_Baseline_MAE': format_mae_with_std(best_mae_str),
            'Best_Baseline_Method': best_name,
            'Improvement_%': round(improvement, 1) if not pd.isna(improvement) else improvement,
        })
        rows_means.append({
            'Station': station,
            'Gap_Length': int(gap),
            'DynamicSeq2SeqXGB_MAE': round(dyn_mae_mean, 2),
            'Best_Baseline_MAE': round(best_mae_mean, 2),
            'Best_Baseline_Method': best_name,
            'Improvement_%': round(improvement, 1) if not pd.isna(improvement) else improvement,
        })

    df_we = pd.DataFrame(rows_with_errors).sort_values(['Station', 'Gap_Length'])
    df_means = pd.DataFrame(rows_means).sort_values(['Station', 'Gap_Length'])

    we_file = out_dir / 'table7_selective_compression_results.xlsx'
    df_we.to_excel(we_file, index=False)
    print(f"✅ Summary (mean±std) saved: {we_file}")
    
    # Create Figure 5b
    try:
        figure_path = create_figure5_from_summary(df_we, "Selective")
        print(f"✅ Figure 5b created: {figure_path}")
    except Exception as e:
        print(f"⚠️  Could not create Figure 5b: {e}")

def main():
    """Entry point."""
    print("🔧 RUNNING SELECTIVE COMPRESSION BENCHMARK (pre-trained models)")
    print("="*80)
    
    # Environment
    feature_cols, station_mapping = setup_environment()
    
    # Check filtered data
    if not check_filtered_data():
        return False
    
    all_results = {}
    
    # Process each station
    for app_id, station_name in station_mapping.items():
        try:
            print(f"\n{'='*80}")
            print(f"🎯 PROCESSING STATION: {station_name}")
            print(f"{'='*80}")
            
            tester, metrics_df, comparison_df = process_station(app_id, station_name, feature_cols)
            
            if tester is not None:
                all_results[station_name] = {
                    'tester': tester,
                    'metrics_df': metrics_df,
                    'comparison_df': comparison_df
                }
                print(f"✅ {station_name} - COMPLETED!")
            else:
                print(f"❌ {station_name} - PROCESSING ERROR")
            
        except Exception as e:
            print(f"❌ ERROR processing {station_name}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    print(f"\n🎉 ALL STATIONS COMPLETED!")
    print(f"✅ Successfully processed: {len(all_results)} of {len(station_mapping)}")
    
    # Build summary table
    summary_table = create_summary_table(all_results)
    
    if summary_table is not None:
        print("\n🎉 SELECTIVE BENCHMARK COMPLETED SUCCESSFULLY!")
        print("📊 SUMMARY TABLE CREATED!")
        # Consistent reports
        rebuild_consistent_reports(all_results)
        return True
    else:
        print("❌ Benchmarking failed due to missing results")
        return False

if __name__ == "__main__":
    success = main()
    if not success:
        exit(1) 