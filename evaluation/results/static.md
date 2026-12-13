# Evaluation: static checks only

| Measure | Value |
|---|---|
| date | 2026-12-13 |
| benchmark | main |
| mode | static checks only |
| audits | 13 |
| precision | 1.0 |
| recall | 0.867 |
| true_positives | 13 |
| false_positives | 0 |
| missed | 2 |
| completion_rate | 1.0 |

| Run | Case | Found | False positives | Tools called |
|---|---|---|---|---|
| 1 | demo_churn | 4/4 | 0 | check_leakage, check_validation, check_overfitting, check_metrics |
| 1 | 01_preprocessing_leak | 1/1 | 0 | check_leakage, check_validation, check_overfitting, check_metrics |
| 1 | 02_target_leak | 1/1 | 0 | check_leakage, check_validation, check_overfitting, check_metrics |
| 1 | 03_time_series | 1/1 | 0 | check_leakage, check_validation, check_overfitting, check_metrics |
| 1 | 04_overfitting | 1/1 | 0 | check_leakage, check_validation, check_overfitting, check_metrics |
| 1 | 05_accuracy_imbalanced | 1/1 | 0 | check_leakage, check_validation, check_overfitting, check_metrics |
| 1 | 06_sound | 0/0 | 0 | check_leakage, check_validation, check_overfitting, check_metrics |
| 1 | 07_oversample_before_split | 1/1 | 0 | check_leakage, check_validation, check_overfitting, check_metrics |
| 1 | 08_post_outcome_feature | 0/1 | 0 | check_leakage, check_validation, check_overfitting, check_metrics |
| 1 | 09_manual_feature_selection | 0/1 | 0 | check_leakage, check_validation, check_overfitting, check_metrics |
| 1 | 10_sound_forecast | 0/0 | 0 | check_leakage, check_validation, check_overfitting, check_metrics |
| 1 | 11_tuned_on_test | 1/1 | 0 | check_leakage, check_validation, check_overfitting, check_metrics |
| 1 | 12_wrong_metric_no_split | 2/2 | 0 | check_leakage, check_validation, check_overfitting, check_metrics |

## Misses and false positives

- Run 1, 08_post_outcome_feature, missed: autopsy_ordered is known only after death
- Run 1, 09_manual_feature_selection, missed: Label correlation used to pick features before split
