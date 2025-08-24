# Air Quality Data Imputation - Clean Reproducible Repository

This repository contains the complete implementation of the DynamicSeq2SeqXGB algorithm for PM2.5 data imputation as described in our research article.

## 🚀 Quick Start

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure data sources** (Required):
   - The repository already includes necessary data files:
     - `df_hourly_merged.xlsx` - Main dataset with meteorological parameters
     - `beijing_2016.xlsx` - Beijing external validation dataset
     - Additional processed datasets for different compression strategies
   - Pre-trained models are already included in the `models/` directory:
     - Full compression models for 5 stations
     - Selective compression models for 5 stations
     - Beijing external validation model
   - **Alternative data sources:**
     - Raw data files: `PRSA_Data_Guanyuan_20130301-20170228.csv` + meteorological data
     - Database: Configure `air_quality_data.sqlite` path in `src/scripts/01_prepare_data.py`

3. **Run the complete pipeline:**
   ```bash
   # Option 1: Run all steps automatically
   python src/scripts/00_run_all.py

   # Option 2: Skip data preparation if already done
   python src/scripts/00_run_all.py --skip-data-prep

   # Option 3: Run individual scripts step by step (see Pipeline Scripts section)
   ```

4. **Alternative: Manual step-by-step execution:**
   ```bash
   # Data preparation (includes Figures 4, S1, S2)
   python src/scripts/01_prepare_data.py

   # Selective compression filtering
   python src/scripts/02_run_filtering.py

   # Benchmarking (load pre-trained models)
   python src/scripts/03_run_full_benchmark.py
   python src/scripts/04_run_filtered_benchmark.py

   # Analysis and comparison
   python src/scripts/05_compres_strat_comparing.py
   python src/scripts/06_correlation_analysis.py

   # External validation (Beijing)
   python src/scripts/07_external_validation.py
   ```

## 📁 Repository Structure

- `data/` - Input datasets and processed data:
  - **Primary datasets:**
    - `df_hourly_merged.xlsx` - Main dataset with meteorological parameters (required for full pipeline)
    - `beijing_2016.xlsx` - Beijing external validation dataset (Guanyuan station)
  - **Processed datasets:**
    - `df_hourly_filtered.xlsx` - Outlier-cleaned dataset for full compression strategy
    - `df_hourly_selective_70.xlsx` - Selective compression dataset (70% completeness threshold)
    - `df_hourly_merged_experimental_filtered.xlsx` - Experimental filtered dataset
  - **Raw data:**
    - `PRSA_Data_Guanyuan_20130301-20170228.csv` - Raw Beijing air quality data (2013-2017)
    - `UASP.07.05.2024.20.07.2025.1.0.0.ru.utf8.00000000.csv` - Raw meteorological data
- `models/` - Pre-trained models and scalers:
  - `full_compression/` - Models for full compression strategy:
    - 5 station-specific models: `app_center`, `app_2pavlodar`, `app_pspu`, `app_metallurg`, `app_zaton`
    - `scalers/` - Directory for data scalers (currently empty)
  - `selective_compression/` - Models for selective compression strategy (70% completeness):
    - 5 station-specific models with `_filtered_70` suffix
    - `scalers/` - Directory for data scalers (currently empty)
  - `external/beijing/` - Beijing external validation model:
    - `beijing_dynamic_seq2seq_xgb_model.joblib` - Trained model for Guanyuan station
    - `beijing_scaler.joblib` - Data scaler for Beijing dataset
- `src/scripts/` - Pipeline scripts (01-07 + dev scripts)
- `src/modules/` - Core algorithm modules
- `outputs/` - Generated results and artifacts:
  - `figures/` - Article figures and plots:
    - Main figures (1-9): `figure1_*.jpg`, `figure4_*.png`, `figure5a_*.png`, `figure5b_*.png`, `figure6_*.png`, `figure7_*.png`, `figure8_*.png`
    - `supplementary/` - Additional figures and station-specific plots:
      - Individual station figures (10+ files per station)
      - Summary figures: `figure_s1_*.png`, `figure_s2_*.png` (5 files), `figure_s3_*.png` (7 files)
      - Analysis figures: `correlation_matrix_heatmap.png`, `significant_correlations.png`, `improvement_correlations.png`
      - Beijing validation: `figure_s4_*.png`, `figure_s5_*.png`, `figure_s6_*.png`
  - `tables/` - Performance metrics and analysis tables:
    - Main tables (1-9): Station network, outlier detection, data quality, compression impact, benchmarking results
    - `supplementary/` - Additional analysis tables:
      - Benchmark details: `s1_*.xlsx`, `s2_*.xlsx` (detailed station-by-station results)
      - Correlation analysis: `s3_*.xlsx`, `correlation_p_values.xlsx`, `station_characteristics.xlsx`
      - Reports: `correlation_analysis_report.md`, `significant_correlations.xlsx`
  - `data/` - Processed and imputed datasets:
    - `best_imputed_beijing.xlsx` - Best imputation results for Beijing dataset
    - `completeness_stats_beijing.xlsx` - Beijing data completeness statistics
  - `models/` - Saved models and artifacts:
    - `external/` - External validation models (if retrained)
- `docs/` - Technical documentation:
  - `manual_figures/` - Static (non-generated) article figures:
    - `figure1_data_preprocessing_workflow.jpg` - Data preprocessing workflow diagram
    - `figure2_dynamicseq2seqxgb_model_architecture.jpg` - DynamicSeq2SeqXGB model architecture
    - `figure3_benchmarking_workflow.jpg` - Comprehensive benchmarking methodology

## 📋 Pipeline Scripts

### Data Preparation (01-02)
- `01_prepare_data.py` - Comprehensive data preparation:
  - Data cleaning, outlier detection, feature engineering
  - Generates Tables 2-3, Figures 4, S1, S2
  - Creates datasets for full and selective compression

- `02_run_filtering.py` - Selective compression filtering:
  - Applies 70% completeness threshold
  - Generates Tables 4-5, compression impact analysis
  - Creates high-quality modeling subset

### Benchmarking (03-04)
- `03_run_full_benchmark.py` - Full compression strategy:
  - Loads pre-trained models for reproducibility
  - Generates Table 6, scatter plots
  - Evaluates imputation performance on complete dataset

- `04_run_filtered_benchmark.py` - Selective compression strategy:
  - Loads pre-trained models for reproducibility
  - Generates Table 7, scatter plots
  - Evaluates imputation performance on filtered dataset

### Analysis and Comparison (05-06)
- `05_compres_strat_comparing.py` - Strategy comparison:
  - Compares full vs selective compression strategies
  - Generates Table 8, Figure S3 (all stations scatter plot)
  - Performance metrics analysis and recommendations

- `06_correlation_analysis.py` - Correlation analysis:
  - Station characteristics vs strategy effectiveness
  - Generates Table S3 (Pearson correlation matrix)
  - Statistical significance testing and visualization

### External Validation (07)
- `07_external_validation.py` - Beijing dataset validation:
  - External validation using Guanyuan station data
  - Generates Table 9, Figures S4, S5, S6
  - Complex degradation scenarios testing

### Orchestrator Script (00)
- `00_run_all.py` - Pipeline orchestrator:
  - Runs complete analysis pipeline automatically
  - Supports `--skip-data-prep` flag
  - Error handling and progress reporting

## 🔧 Developer Scripts

- `dev_get_data.py` - Raw data transfer to SQLite database (developers only, not in main pipeline)

## 📊 Outputs

All results are organized by content type:

### Figures (`outputs/figures/`)
- **Static figures** (manual, in `docs/manual_figures/`):
  - `figure1_data_preprocessing_workflow.jpg` - Data preprocessing workflow
  - `figure2_dynamicseq2seqxgb_model_architecture.jpg` - Model architecture
  - `figure3_benchmarking_workflow.jpg` - Benchmarking methodology

- **Generated figures** (in main folder):
  - `figure4_temporal_completeness_and_gap_ecdf.png` - Completeness analysis
  - `figure5a_full_compression_comparison.png` - Full compression results
  - `figure5b_selective_compression_comparison.png` - Selective compression results
  - `figure6_strategy_advantage_heatmap.png` - Strategy comparison heatmap
  - `figure7_mae_gap_length_dependency.png` - Performance by gap length
  - `figure8_beijing_external_validation.png` - Beijing validation results

- **Supplementary figures** (`supplementary/` folder):
  - **Station-specific plots**: Individual figures for each station (10+ files per station)
  - **Summary figures**:
    - `figure_s1_completeness_summary.png` - Station completeness overview
    - `figure_s2_*_hourly_completeness.png` (5 files) - Hourly completeness patterns
    - `figure_s3_*_scatter.png` (7 files) - Scatter plots and combined analysis
  - **Analysis figures**:
    - `correlation_matrix_heatmap.png` - Correlation heatmap
    - `significant_correlations.png` - Significant correlations plot
    - `improvement_correlations.png` - Improvement correlations plot
  - **Beijing validation**:
    - `figure_s4_beijing_data_characteristics.png` - Beijing data characteristics
    - `figure_s5_beijing_degradation_analysis.png` - Degradation analysis
    - `figure_s6_beijing_methods_benchmark.png` - Beijing methods comparison

### Tables (`outputs/tables/`)
- **Main article tables**:
  - `table1_station_network.xlsx` - Station network overview
  - `table2_outlier_detection_results.xlsx` - Outlier detection results
  - `table3_data_quality_characteristics.xlsx` - Data quality metrics
  - `table4_compression_impact.xlsx` - Compression strategy impact
  - `table5_data_quality_characteristics_and_compression_strategy_outcomes.xlsx` - Strategy outcomes
  - `table6_full_compression_results.xlsx` - Full compression benchmarking
  - `table7_selective_compression_results.xlsx` - Selective compression benchmarking
  - `table8_full_vs_selective_direct_comparison.xlsx` - Strategy comparison
  - `table9_beijing_external_validation.xlsx` - Beijing external validation
  - `table_s3_pearson_correlation_matrix.xlsx` - Correlation matrix (alternative format)

- **Supplementary tables** (`supplementary/` folder):
  - **Detailed benchmarking**:
    - `s1_full_compression_benchmark.xlsx` - Full compression detailed results
    - `s2_selective_compression_benchmark.xlsx` - Selective compression detailed results
  - **Correlation analysis**:
    - `s3_correlation_matrix.xlsx` - Station characteristics correlation matrix
    - `correlation_p_values.xlsx` - Statistical significance tests
    - `station_characteristics.xlsx` - Station characteristics data
    - `significant_correlations.xlsx` - Significant correlations summary
  - **Reports**:
    - `correlation_analysis_report.md` - Correlation analysis report
    - `README.txt` - Table generation information

### Data (`outputs/data/`)
- **Imputed datasets**:
  - `best_imputed_beijing.xlsx` - Best imputation results for Beijing
  - `completeness_stats_beijing.xlsx` - Beijing completeness statistics

### Models (`outputs/models/`)
- **Retrained models** (if any):
  - `external/` - External validation models (if retrained locally)

## ⚠️ Important Notes

- **Data sources**: Pipeline can start from either:
  - Excel files in `data/` directory (recommended for reproducibility)
  - `air_quality_data.sqlite` database (alternative for full data pipeline)
- **Model loading**: Pre-trained models are loaded by default for reproducibility
- **Model retraining**: To retrain models, modify the benchmark scripts (training code is commented)
- **Clean room compliance**: Repository structure follows technical plan specifications
