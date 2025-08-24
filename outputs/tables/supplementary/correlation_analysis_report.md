# Correlation Analysis: Station Characteristics and Strategy Effectiveness

## Overview
This report presents the results of Pearson correlation analysis between characteristics 
of air monitoring stations and the effectiveness of gap-filling strategies.

## Methodology
- **Method**: Pearson Correlation
- **Significance levels**: * p<0.05, ** p<0.01, *** p<0.001
- **Number of stations**: 9
- **Number of variables**: 9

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
- **Completeness_% ↔ Missing_Count**: r = -1.000 *** (p = 0.000, negative)
- **Full_Compression_MAE ↔ Std_PM25**: r = 0.997 ** (p = 0.003, positive)
- **Selective_Compression_MAE ↔ Mean_PM25**: r = 0.996 ** (p = 0.004, positive)
- **Full_Compression_MAE ↔ Selective_Compression_MAE**: r = 0.990 ** (p = 0.010, positive)
- **Selective_Compression_MAE ↔ Std_PM25**: r = 0.984 * (p = 0.016, positive)
- **Full_Compression_MAE ↔ Mean_PM25**: r = 0.975 * (p = 0.025, positive)
- **Mean_PM25 ↔ Std_PM25**: r = 0.967 * (p = 0.033, positive)

### Strong Correlations (|r| > 0.7)
- **Completeness_% ↔ Missing_Count**: r = -1.000 *** (p = 0.000, negative)
- **Full_Compression_MAE ↔ Std_PM25**: r = 0.997 ** (p = 0.003, positive)
- **Selective_Compression_MAE ↔ Mean_PM25**: r = 0.996 ** (p = 0.004, positive)
- **Full_Compression_MAE ↔ Selective_Compression_MAE**: r = 0.990 ** (p = 0.010, positive)
- **Selective_Compression_MAE ↔ Std_PM25**: r = 0.984 * (p = 0.016, positive)
- **Full_Compression_MAE ↔ Mean_PM25**: r = 0.975 * (p = 0.025, positive)
- **Mean_PM25 ↔ Std_PM25**: r = 0.967 * (p = 0.033, positive)

### Top-3 Correlations with Strategy Improvement
- **Homogeneity**: r = 0.886 (positive, strong)
- **Std_PM25**: r = -0.860 (negative, strong)
- **Full_Compression_MAE**: r = -0.859 (negative, strong)

## Practical Conclusions

### Factors Affecting Strategy Selection:

1. **Completeness**: -0.087
2. **Mean PM2.5**: -0.725
3. **Total Records**: -0.109

## Output Files
- **Correlation matrix**: outputs\tables\supplementary\s3_correlation_matrix.xlsx
- **P-values**: outputs\tables\supplementary\correlation_p_values.xlsx
- **Station characteristics**: outputs\tables\supplementary\station_characteristics.xlsx
- **Significant correlations**: outputs\tables\supplementary\significant_correlations.xlsx
- **Visualizations**: outputs/figures/supplementary/

## Conclusion
Correlation analysis revealed key factors affecting the effectiveness of gap-filling strategies.
The obtained results can be used for developing adaptive strategy selection algorithms.
