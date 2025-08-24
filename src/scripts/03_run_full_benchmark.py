#!/usr/bin/env python3
"""
Full compression benchmarking for DynamicSeq2SeqXGB (CLEAN ROOM).

Policy:
- English-only outputs (logs, figure labels, table headers).
- DO NOT train by default. Load pre-trained models from models/full_compression/.
- Synthetic gap generation and baselines are evaluated consistently across runs.

Usage: python 03_run_full_benchmark.py
"""

import sys
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import builtins
import sys

# Make printing safe on Windows consoles without emoji support
_orig_print = builtins.print
def print(*args, **kwargs):
    enc = sys.stdout.encoding or 'utf-8'
    safe_args = []
    for a in args:
        s = str(a)
        try:
            s.encode(enc)
        except UnicodeEncodeError:
            s = s.encode(enc, errors='ignore').decode(enc, errors='ignore')
        safe_args.append(s)
    _orig_print(*safe_args, **kwargs)
from pathlib import Path

# Добавляем путь к модулям
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'modules'))

from dynamic_model_module import (
    DynamicSeq2SeqXGBTester,
    load_and_preprocess_data,
    test_synthetic_gaps_corrected,
    test_baseline_methods_on_synthetic_gaps,
    evaluate_model,
)
from figure_generator import create_figure5_from_summary
import joblib
import time

def setup_environment():
    """Define environment and parameters."""
    # Parameters
    FEATURE_COLS_EXOG = ['Ff', 'DD', 'air_temperature', 'air_humidity', 'hour', 'season']
    TARGET_COL_NAME_IN_SOURCE_DF = "pm25_hourly"
    
    station_mapping = {
        '16098828': 'app_center',
        '16101230': 'app_2pavlodar', 
        '16101231': 'app_pspu',
        '16101232': 'app_metallurg',
        '16101233': 'app_zaton'
    }
    
    return FEATURE_COLS_EXOG, TARGET_COL_NAME_IN_SOURCE_DF, station_mapping

def check_data_file():
    """Check required data presence."""
    data_path = Path('data/df_hourly_merged.xlsx')
    if not data_path.exists():
        print(f"❌ Missing file: {data_path}")
        print("   Run data preparation first: python 01_prepare_data.py")
        return False
    return True

def process_station(app_id, station_name, feature_cols, target_col, gap_lengths=None, n_runs=10, missing_fraction=0.05):
    """Evaluate a single station using the pre-trained model (no training)."""
    if gap_lengths is None:
        gap_lengths = [5, 12, 24, 48, 72]
    print(f"\n{'='*80}")
    print(f"🚀 Station: {station_name} (ID: {app_id})")
    print(f"{'='*80}")
    
    try:
        # Load data
        df_full_multi, data_scaled_multi, scaler_multi, numeric_cols_multi = load_and_preprocess_data(
            "data/df_hourly_merged.xlsx", 
            target_column=target_col, 
            feature_cols=feature_cols,
            app_id=int(app_id)
        )
        
        print(f"📊 Data loaded:")
        print(f"   - Full series rows: {len(df_full_multi)}")
        print(f"   - Dense rows: {len(data_scaled_multi)}")
        print(f"   - Dropped NaN rows: {len(df_full_multi) - len(data_scaled_multi)}")
        
        # Basic data sufficiency check
        if len(data_scaled_multi) < 200:
            print(f"⚠️  Not enough dense data for {station_name}, skipping")
            return None, None, None
                
        # Initialize tester
        feature_indices = list(range(len(numeric_cols_multi)))
        tester_corrected = DynamicSeq2SeqXGBTester(
            df_full_multi, data_scaled_multi, scaler_multi, feature_cols=feature_indices
        )
        
        # Outputs and pre-trained model
        output_dir = f"outputs/figures/supplementary/{station_name}/"
        model_path = Path("models/full_compression") / f"{station_name}_corrected_multiseq2seq_xgb_model.joblib"
        if not model_path.exists():
            print(f"❌ Missing pre-trained model: {model_path}")
            return None, None, None
        model = joblib.load(model_path)

        # Evaluate loaded model (no training)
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
                # baselines on identical masks
                baselines = test_baseline_methods_on_synthetic_gaps(
                    data_scaled_multi, gap_length, scaler_multi, tester_corrected.feature_cols,
                    missing_fraction=missing_fraction, random_state=run
                )
                for method_name, method_metrics in baselines.items():
                    baseline_metrics_runs[method_name].append([
                        method_metrics['MAE'], method_metrics['RMSE'], method_metrics['R2'], method_metrics['MAPE']
                    ])
                run_times.append(time.time() - t0)

            # aggregate
            metrics_array = np.array(metrics_runs)
            tester_corrected.results[gap_length] = {
                "MAE": {"mean": float(np.mean(metrics_array[:,0])), "std": float(np.std(metrics_array[:,0]))},
                "RMSE": {"mean": float(np.mean(metrics_array[:,1])), "std": float(np.std(metrics_array[:,1]))},
                "R2": {"mean": float(np.mean(metrics_array[:,2])), "std": float(np.std(metrics_array[:,2]))},
                "MAPE": {"mean": float(np.mean(metrics_array[:,3])), "std": float(np.std(metrics_array[:,3]))},
                "run_times": run_times,
                "total_time": float(sum(run_times)),
            }
            tester_corrected.predictions[gap_length] = {
                "all_true": np.concatenate(all_true_runs),
                "all_pred": np.concatenate(all_pred_runs),
            }
            # baselines aggregate
            tester_corrected.baseline_results[gap_length] = {}
            for method_name, method_runs in baseline_metrics_runs.items():
                if method_runs:
                    method_array = np.array(method_runs)
                    tester_corrected.baseline_results[gap_length][method_name] = {
                        "MAE": {"mean": float(np.mean(method_array[:,0])), "std": float(np.std(method_array[:,0]))},
                        "RMSE": {"mean": float(np.mean(method_array[:,1])), "std": float(np.std(method_array[:,1]))},
                        "R2": {"mean": float(np.mean(method_array[:,2])), "std": float(np.std(method_array[:,2]))},
                        "MAPE": {"mean": float(np.mean(method_array[:,3])), "std": float(np.std(method_array[:,3]))},
                    }
        
        print(f"📈 Summarizing results...")
        
        # Generate metrics tables and scatter plots
        metrics_df, comparison_df = tester_corrected.summarize_results(
            visualize=True, 
            output_dir=output_dir
        )
        
        # Add station column for later joins
        comparison_df['Station'] = station_name
        # Optional: fill real gaps (disabled in clean room for speed). Uncomment to enable.
        # df_filled = fill_real_gaps(
        #     df_full_multi,
        #     model_path=str(model_path),
        #     scaler=scaler_multi,
        #     column=target_col,
        #     feature_names=feature_cols,
        #     feature_indices=feature_indices
        # )
        # Path('outputs/data').mkdir(parents=True, exist_ok=True)
        # df_filled.to_csv(f"outputs/data/{station_name}_corrected_filled_multi.csv", index=False)

        return comparison_df, tester_corrected, station_name
        
    except Exception as e:
        print(f"❌ ERROR for station {station_name}: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None

def collect_results(comparison_tables, testers):
    """Сбор результатов всех станций"""
    results_summary = []
    
    for station_name, tester in testers.items():
        if tester is None:
            continue
            
        # Собираем краткую сводку для финального отчета
        for gap_length in [5, 12, 24, 48, 72]:
            if gap_length in tester.results:
                mae_dynamic = tester.results[gap_length]['MAE']['mean']
                
                # Лучший базовый метод
                best_baseline_mae = float('inf')
                best_baseline_name = 'N/A'
                
                if gap_length in tester.baseline_results:
                    for method_name, method_results in tester.baseline_results[gap_length].items():
                        method_mae = method_results['MAE']['mean']
                        if method_mae < best_baseline_mae:
                            best_baseline_mae = method_mae
                            best_baseline_name = method_name
                
                improvement = (best_baseline_mae - mae_dynamic) / best_baseline_mae * 100 if best_baseline_mae != float('inf') else 0
                
                results_summary.append({
                    'Station': station_name,
                    'Gap_Length': gap_length,
                    'DynamicSeq2SeqXGB_MAE': mae_dynamic,
                    'Best_Baseline_MAE': best_baseline_mae if best_baseline_mae != float('inf') else None,
                    'Best_Baseline_Method': best_baseline_name,
                    'Improvement_%': improvement
                })
    
    return results_summary

def analyze_results(results_summary, all_comparison_tables):
    """Analyze and print aggregate results."""
    if not results_summary:
        print("❌ No results to analyze")
        return None
        
    results_df = pd.DataFrame(results_summary)
    
    print(f"\n📈 Aggregate analysis")
    print("="*80)
    
    # Group by gap length
    for gap_length in [5, 12, 24, 48, 72]:
        gap_data = results_df[results_df['Gap_Length'] == gap_length]
        if not gap_data.empty:
            print(f"\n🔍 GAP LENGTH {gap_length}h:")
            print("-" * 50)
            
            avg_improvement = gap_data['Improvement_%'].mean()
            avg_dynamic_mae = gap_data['DynamicSeq2SeqXGB_MAE'].mean()
            avg_baseline_mae = gap_data['Best_Baseline_MAE'].mean()
            
            print(f"📊 Mean MAE (DynamicSeq2SeqXGB): {avg_dynamic_mae:.3f}")
            print(f"📊 Mean MAE (best baseline): {avg_baseline_mae:.3f}")
            print(f"🚀 Mean improvement: {avg_improvement:.1f}%")
            
            # Per-station view
            for _, row in gap_data.iterrows():
                print(f"   {row['Station']:<15}: {row['DynamicSeq2SeqXGB_MAE']:.3f} vs {row['Best_Baseline_MAE']:.3f} ({row['Best_Baseline_Method']}) → {row['Improvement_%']:+.1f}%")
    
    # Overall stats
    overall_improvement = results_df['Improvement_%'].mean()
    wins = (results_df['Improvement_%'] > 0).sum()
    total = len(results_df)
    
    print(f"\n🎯 OVERALL:")
    print(f"   📈 Avg improvement: {overall_improvement:.1f}%")
    print(f"   🏆 Wins (Dynamic vs best baseline): {wins}/{total} ({wins/total*100:.1f}%)")
    print(f"   📊 Stations processed: {results_df['Station'].nunique()}")
    
    return results_df

def save_results(results_df, all_comparison_tables):
    """Save consolidated results to outputs/tables and outputs/data."""
    print(f"\n💾 Saving results...")
    
    # Outputs
    Path('outputs/tables').mkdir(parents=True, exist_ok=True)
    Path('outputs/data').mkdir(parents=True, exist_ok=True)
    
    # Combined methods comparison
    if all_comparison_tables:
        combined_comparison = pd.concat(all_comparison_tables, ignore_index=True)
        
        # Save to supplementary folder for script 06_create_figure5_baseline_comparison.py
        Path('outputs/tables/supplementary').mkdir(parents=True, exist_ok=True)
        comparison_file = "outputs/tables/supplementary/s1_full_compression_benchmark.xlsx"
        combined_comparison.to_excel(comparison_file, index=False)
        print(f"✅ Methods comparison saved: {comparison_file}")

        # Дополнительно: пересобираем консистентные сводки (с ошибками и без) из объединенной таблицы
        def _parse_mean(val):
            s = str(val)
            if '±' in s:
                s = s.split('±')[0].strip()
            try:
                return float(s)
            except Exception:
                return float('nan')

        baseline_methods = {
            'Linear Interpolation',
            'Forward Fill',
            'Backward Fill',
            'Rolling Mean',
        }

        rows_with_errors = []
        rows_means = []
        cc = combined_comparison.copy()
        cc.columns = [str(c).strip() for c in cc.columns]
        for (station, gap), grp in cc.groupby(['Station', 'Gap Length (h)']):
            dyn = grp[grp['Method'] == 'DynamicSeq2SeqXGB']
            if dyn.empty:
                continue
            dyn_mae_str = str(dyn.iloc[0]['MAE'])
            dyn_mae_mean = _parse_mean(dyn_mae_str)

            base_grp = grp[grp['Method'].isin(baseline_methods)].copy()
            if base_grp.empty:
                continue
            base_grp['MAE_mean'] = base_grp['MAE'].apply(_parse_mean)
            best_idx = base_grp['MAE_mean'].idxmin()
            best = base_grp.loc[best_idx]
            best_name = str(best['Method'])
            best_mae_str = str(best['MAE'])
            best_mae_mean = float(best['MAE_mean'])

            improvement = (best_mae_mean - dyn_mae_mean) / best_mae_mean * 100.0 if best_mae_mean > 0 else float('nan')

            rows_with_errors.append({
                'Station': station,
                'Gap_Length': int(gap),
                'DynamicSeq2SeqXGB_MAE': dyn_mae_str,
                'Best_Baseline_MAE': best_mae_str,
                'Best_Baseline_Method': best_name,
                'Improvement_%': improvement,
            })
            rows_means.append({
                'Station': station,
                'Gap_Length': int(gap),
                'DynamicSeq2SeqXGB_MAE': dyn_mae_mean,
                'Best_Baseline_MAE': best_mae_mean,
                'Best_Baseline_Method': best_name,
                'Improvement_%': improvement,
            })

        df_we = pd.DataFrame(rows_with_errors).sort_values(['Station', 'Gap_Length'])
        df_means = pd.DataFrame(rows_means).sort_values(['Station', 'Gap_Length'])

        we_file = "outputs/tables/table6_full_compression_results.xlsx"
        df_we.to_excel(we_file, index=False)
        print(f"✅ Summary (mean±std) saved: {we_file}")
        
        # Create Figure 5a
        try:
            figure_path = create_figure5_from_summary(df_we, "Full")
            print(f"✅ Figure 5a created: {figure_path}")
        except Exception as e:
            print(f"⚠️  Could not create Figure 5a: {e}")
    
    return results_df

def create_summary_visualization(results_df):
    """Create an aggregate visualization (optional)."""
    print(f"\n📊 Creating aggregate plots...")
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12), dpi=300)
    
    # График 1: MAE по длинам пропусков
    ax1 = axes[0, 0]
    gap_lengths = sorted(results_df['Gap_Length'].unique())
    dynamic_maes = [results_df[results_df['Gap_Length'] == gl]['DynamicSeq2SeqXGB_MAE'].mean() for gl in gap_lengths]
    baseline_maes = [results_df[results_df['Gap_Length'] == gl]['Best_Baseline_MAE'].mean() for gl in gap_lengths]
    
    x = np.arange(len(gap_lengths))
    width = 0.35
    
    ax1.bar(x - width/2, dynamic_maes, width, label='DynamicSeq2SeqXGB', color='blue', alpha=0.7)
    ax1.bar(x + width/2, baseline_maes, width, label='Best Baseline', color='red', alpha=0.7)
    
    ax1.set_xlabel('Gap Length (hours)', fontsize=14)
    ax1.set_ylabel('MAE (µg/m³)', fontsize=14)
    ax1.set_title('Corrected Algorithm: MAE Comparison', fontsize=16, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(gap_lengths)
    ax1.legend(fontsize=12)
    ax1.grid(True, alpha=0.3)
    
    # График 2: Улучшение по длинам пропусков
    ax2 = axes[0, 1]
    improvements = [results_df[results_df['Gap_Length'] == gl]['Improvement_%'].mean() for gl in gap_lengths]
    
    bars = ax2.bar(gap_lengths, improvements, color=['green' if imp > 0 else 'red' for imp in improvements], alpha=0.7)
    ax2.set_xlabel('Gap Length (hours)', fontsize=14)
    ax2.set_ylabel('Improvement (%)', fontsize=14)
    ax2.set_title('Performance Improvement by Gap Length', fontsize=16, fontweight='bold')
    ax2.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    ax2.grid(True, alpha=0.3)
    
    # Добавляем значения на столбцы
    for bar, imp in zip(bars, improvements):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + (1 if height > 0 else -3),
                f'{imp:.1f}%', ha='center', va='bottom' if height > 0 else 'top', fontsize=11)
    
    # График 3: Результаты по станциям
    ax3 = axes[1, 0]
    station_improvements = results_df.groupby('Station')['Improvement_%'].mean().sort_values(ascending=True)
    
    bars = ax3.barh(range(len(station_improvements)), station_improvements.values, 
                    color=['green' if imp > 0 else 'red' for imp in station_improvements.values], alpha=0.7)
    ax3.set_yticks(range(len(station_improvements)))
    ax3.set_yticklabels(station_improvements.index, fontsize=12)
    ax3.set_xlabel('Average Improvement (%)', fontsize=14)
    ax3.set_title('Average Performance by Station', fontsize=16, fontweight='bold')
    ax3.axvline(x=0, color='black', linestyle='--', alpha=0.5)
    ax3.grid(True, alpha=0.3)
    
    # График 4: Распределение улучшений
    ax4 = axes[1, 1]
    ax4.hist(results_df['Improvement_%'], bins=20, color='skyblue', alpha=0.7, edgecolor='black')
    ax4.axvline(x=0, color='red', linestyle='--', linewidth=2, label='No improvement')
    ax4.axvline(x=results_df['Improvement_%'].mean(), color='green', linestyle='-', linewidth=2, 
                label=f'Mean: {results_df["Improvement_%"].mean():.1f}%')
    ax4.set_xlabel('Improvement (%)', fontsize=14)
    ax4.set_ylabel('Frequency', fontsize=14)
    ax4.set_title('Distribution of Performance Improvements', fontsize=16, fontweight='bold')
    ax4.legend(fontsize=12)
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Сохраняем график (отключено по требованию)
    # os.makedirs('outputs/figures/summary_corrected', exist_ok=True)
    # plot_file = 'outputs/figures/summary_corrected/corrected_algorithm_all_stations.png'
    # plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    # plt.show()
    
    # print(f"✅ Aggregate figure saved: {plot_file}")
    print(f"📊 Aggregate visualization created (not saved)")

def main():
    """Entry point."""
    print("🔧 RUNNING FULL COMPRESSION BENCHMARK (pre-trained models)")
    print("="*80)
    print("Notes:")
    print("✅ Synthetic gaps on dense data")
    print("✅ Identical masks across methods") 
    print("✅ No training; loading pre-trained models")
    print("="*80)
    
    # Настройка окружения
    feature_cols, target_col, station_mapping = setup_environment()
    
    # Проверка файла данных
    if not check_data_file():
        return False
    
    # Собираем результаты
    results_summary = []
    all_comparison_tables = []
    testers = {}
    
    # Process each station
    for app_id, station_name in station_mapping.items():
        comparison_df, tester, processed_station = process_station(app_id, station_name, feature_cols, target_col)
        
        if comparison_df is not None:
            all_comparison_tables.append(comparison_df)
            testers[processed_station] = tester
    
    print(f"\n🎯 All stations processed!")
    
    # Collect results
    results_summary = collect_results(all_comparison_tables, testers)
    
    # Analyze results
    results_df = analyze_results(results_summary, all_comparison_tables)
    
    if results_df is not None:
        # Save results
        save_results(results_df, all_comparison_tables)
        
        # Create optional aggregate visualization
        create_summary_visualization(results_df)
        
        print("\n🎉 FULL BENCHMARK COMPLETED SUCCESSFULLY!")
        return True
    else:
        return False

if __name__ == "__main__":
    success = main()
    if not success:
        exit(1) 