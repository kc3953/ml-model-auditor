# Evaluation: agent (gpt-6-luna)

| Measure | Value |
|---|---|
| date | 2026-12-13 |
| benchmark | main |
| mode | agent (gpt-6-luna) |
| audits | 39 |
| precision | 0.918 |
| recall | 1.0 |
| true_positives | 45 |
| false_positives | 4 |
| missed | 0 |
| completion_rate | 1.0 |
| median_latency_s | 4.7 |
| max_latency_s | 10.4 |
| mean_input_tokens | 3366 |
| mean_output_tokens | 729 |
| mean_cost_usd | 0.00044 |
| total_cost_usd | 0.0171 |

| Run | Case | Found | False positives | Tools called |
|---|---|---|---|---|
| 1 | demo_churn | 4/4 | 0 | inspect_dataset, check_leakage, check_validation, check_overfitting, check_metrics |
| 1 | 01_preprocessing_leak | 1/1 | 0 | check_leakage, check_validation, check_overfitting, check_metrics |
| 1 | 02_target_leak | 1/1 | 0 | inspect_dataset, check_leakage, check_validation, check_overfitting, check_metrics |
| 1 | 03_time_series | 1/1 | 0 | inspect_dataset, check_leakage, check_validation, check_overfitting, check_metrics |
| 1 | 04_overfitting | 1/1 | 0 | check_leakage, check_validation, check_overfitting, check_metrics |
| 1 | 05_accuracy_imbalanced | 1/1 | 1 | check_leakage, check_validation, check_overfitting, check_metrics |
| 1 | 06_sound | 0/0 | 0 | check_leakage, check_validation, check_overfitting, check_metrics, inspect_dataset |
| 1 | 07_oversample_before_split | 1/1 | 0 | check_leakage, check_validation, check_metrics |
| 1 | 08_post_outcome_feature | 1/1 | 0 | check_leakage, check_validation, check_metrics |
| 1 | 09_manual_feature_selection | 1/1 | 0 | check_leakage, check_validation, check_metrics |
| 1 | 10_sound_forecast | 0/0 | 0 | check_leakage, check_validation, check_metrics |
| 1 | 11_tuned_on_test | 1/1 | 0 | check_leakage, check_validation, check_metrics |
| 1 | 12_wrong_metric_no_split | 2/2 | 0 | check_leakage, check_validation, check_metrics |
| 2 | demo_churn | 4/4 | 0 | inspect_dataset, check_leakage, check_validation, check_overfitting, check_metrics |
| 2 | 01_preprocessing_leak | 1/1 | 0 | check_leakage, check_validation, check_overfitting, check_metrics |
| 2 | 02_target_leak | 1/1 | 0 | inspect_dataset, check_leakage, check_validation, check_overfitting, check_metrics |
| 2 | 03_time_series | 1/1 | 0 | inspect_dataset, check_leakage, check_validation, check_overfitting, check_metrics |
| 2 | 04_overfitting | 1/1 | 0 | check_leakage, check_validation, check_overfitting, check_metrics |
| 2 | 05_accuracy_imbalanced | 1/1 | 1 | check_leakage, check_validation, check_overfitting, check_metrics |
| 2 | 06_sound | 0/0 | 0 | inspect_dataset, check_leakage, check_validation, check_overfitting, check_metrics |
| 2 | 07_oversample_before_split | 1/1 | 1 | check_leakage, check_validation, check_metrics |
| 2 | 08_post_outcome_feature | 1/1 | 0 | check_leakage, check_validation, check_metrics |
| 2 | 09_manual_feature_selection | 1/1 | 0 | check_leakage, check_validation, check_metrics |
| 2 | 10_sound_forecast | 0/0 | 0 | check_leakage, check_validation, check_metrics |
| 2 | 11_tuned_on_test | 1/1 | 0 | check_leakage, check_validation, check_metrics |
| 2 | 12_wrong_metric_no_split | 2/2 | 0 | check_leakage, check_validation, check_metrics |
| 3 | demo_churn | 4/4 | 0 | inspect_dataset, check_leakage, check_validation, check_overfitting, check_metrics |
| 3 | 01_preprocessing_leak | 1/1 | 0 | check_leakage, check_validation, check_overfitting, check_metrics |
| 3 | 02_target_leak | 1/1 | 0 | inspect_dataset, check_leakage, check_validation, check_overfitting, check_metrics |
| 3 | 03_time_series | 1/1 | 0 | inspect_dataset, check_leakage, check_validation, check_overfitting, check_metrics |
| 3 | 04_overfitting | 1/1 | 0 | check_leakage, check_validation, check_overfitting, check_metrics |
| 3 | 05_accuracy_imbalanced | 1/1 | 1 | check_leakage, check_validation, check_overfitting, check_metrics |
| 3 | 06_sound | 0/0 | 0 | inspect_dataset, check_leakage, check_validation, check_overfitting, check_metrics |
| 3 | 07_oversample_before_split | 1/1 | 0 | check_leakage, check_validation, check_metrics |
| 3 | 08_post_outcome_feature | 1/1 | 0 | check_leakage, check_validation, check_metrics |
| 3 | 09_manual_feature_selection | 1/1 | 0 | check_leakage, check_validation, check_metrics |
| 3 | 10_sound_forecast | 0/0 | 0 | check_leakage, check_validation, check_metrics |
| 3 | 11_tuned_on_test | 1/1 | 0 | check_leakage, check_validation, check_metrics |
| 3 | 12_wrong_metric_no_split | 2/2 | 0 | check_leakage, check_validation, check_metrics |

## Misses and false positives

- Run 1, 05_accuracy_imbalanced, false positive: [Medium, suspected, agent] Synthetic data cannot validate fraud-detection performance
- Run 2, 05_accuracy_imbalanced, false positive: [High, suspected, agent] Synthetic classification data does not validate fraud detection
- Run 2, 07_oversample_before_split, false positive: [High, suspected, agent] Evaluation uses an artificially balanced test set
- Run 3, 05_accuracy_imbalanced, false positive: [Medium, suspected, agent] Synthetic data does not validate fraud-detection performance
