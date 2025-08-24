#!/usr/bin/env python3
"""
Optional orchestrator script to run the complete air quality data analysis pipeline.

This script executes all analysis steps in the correct order:
1. Data preparation (scripts 01-02) - starts from existing air_quality_data.sqlite or df_hourly_merged.xlsx
2. Model benchmarking (scripts 03-04)
3. Strategy comparison and correlation analysis (scripts 05-06)
4. External validation (script 07)

Usage:
    python src/scripts/00_run_all.py [--skip-data-prep] [--skip-training]

Options:
    --skip-data-prep    Skip data preparation steps (01-02), use existing data
    --skip-training     Skip model training, use pre-trained models only (default behavior)

Note:
- By default, this uses pre-trained models for reproducibility.
- The pipeline starts from air_quality_data.sqlite database (not included in repo) or existing df_hourly_merged.xlsx
- dev_get_data.py is for developers only and not included in the main pipeline
- To re-train models, modify the individual benchmark scripts.
"""

import sys
import subprocess
from pathlib import Path
import argparse
import time

# Project paths
SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent

def run_script(script_name: str, description: str) -> bool:
    """Run a script and return success status."""
    script_path = SCRIPT_DIR / script_name
    
    if not script_path.exists():
        print(f"⚠️  Script not found: {script_path}")
        return False
    
    print(f"\n{'='*60}")
    print(f"🚀 Running: {description}")
    print(f"   Script: {script_name}")
    print(f"{'='*60}")
    
    start_time = time.time()
    
    try:
        # Change to project root for execution
        result = subprocess.run(
            [sys.executable, str(script_path)], 
            cwd=PROJECT_ROOT,
            capture_output=False,  # Show output in real-time
            text=True
        )
        
        elapsed = time.time() - start_time
        
        if result.returncode == 0:
            print(f"✅ Completed: {description} ({elapsed:.1f}s)")
            return True
        else:
            print(f"❌ Failed: {description} (exit code: {result.returncode})")
            return False
            
    except Exception as e:
        elapsed = time.time() - start_time
        print(f"❌ Error running {description}: {e} ({elapsed:.1f}s)")
        return False

def main():
    """Main orchestrator function."""
    parser = argparse.ArgumentParser(description="Run complete air quality analysis pipeline")
    parser.add_argument("--skip-data-prep", action="store_true",
                       help="Skip data preparation steps (01-02)")
    parser.add_argument("--skip-training", action="store_true", default=True,
                       help="Skip model training, use pre-trained models (default: True)")
    
    args = parser.parse_args()
    
    print("🔬 AIR QUALITY DATA ANALYSIS PIPELINE")
    print("="*60)
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Skip data prep: {args.skip_data_prep}")
    print(f"Skip training: {args.skip_training}")
    
    scripts = []
    
    # Data preparation pipeline (starts from existing air_quality_data.sqlite or df_hourly_merged.xlsx)
    if not args.skip_data_prep:
        scripts.extend([
            ("01_prepare_data.py", "Data cleaning, outlier detection, feature engineering, Figures 4, S1, S2"),
            ("02_run_filtering.py", "Selective compression dataset creation (≥70% completeness)")
        ])

    # Model benchmarking pipeline (always run)
    scripts.extend([
        ("03_run_full_benchmark.py", "Full compression strategy benchmarking"),
        ("04_run_filtered_benchmark.py", "Selective compression strategy benchmarking")
    ])

    # Strategy comparison and correlation analysis (always run)
    scripts.extend([
        ("05_compres_strat_comparing.py", "Compression strategies comparison and Figure S3 generation"),
        ("06_correlation_analysis.py", "Correlation analysis and Table S3 generation")
    ])

    # External validation (always run)
    scripts.extend([
        ("07_external_validation.py", "External validation on Beijing dataset, Figures S4, S5, S6, Table 9")
    ])
    
    # Run pipeline
    failed_scripts = []
    total_start = time.time()
    
    for script_name, description in scripts:
        success = run_script(script_name, description)
        if not success:
            failed_scripts.append(script_name)
    
    # Summary
    total_elapsed = time.time() - total_start
    print(f"\n{'='*60}")
    print("📊 PIPELINE SUMMARY")
    print(f"{'='*60}")
    print(f"Total runtime: {total_elapsed/60:.1f} minutes")
    print(f"Scripts completed: {len(scripts) - len(failed_scripts)}/{len(scripts)}")
    
    if failed_scripts:
        print(f"\n❌ Failed scripts:")
        for script in failed_scripts:
            print(f"   - {script}")
        print(f"\nNote: You can run failed scripts individually for debugging.")
        return False
    else:
        print(f"\n✅ All scripts completed successfully!")
        print(f"\nOutputs available in:")
        print(f"   - outputs/figures/     (Generated figures)")
        print(f"   - outputs/tables/      (Generated tables)")
        print(f"   - outputs/data/        (Filled time series)")
        return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
