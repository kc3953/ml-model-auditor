# Evaluation: agent (gpt-6-luna)

| Measure | Value |
|---|---|
| date | 2026-12-13 |
| benchmark | held-out |
| mode | agent (gpt-6-luna) |
| audits | 18 |
| precision | 1.0 |
| recall | 1.0 |
| true_positives | 12 |
| false_positives | 0 |
| missed | 0 |
| completion_rate | 1.0 |
| median_latency_s | 3.9 |
| max_latency_s | 5.5 |
| mean_input_tokens | 3072 |
| mean_output_tokens | 529 |
| mean_cost_usd | 0.0003 |
| total_cost_usd | 0.0054 |

| Run | Case | Found | False positives | Tools called |
|---|---|---|---|---|
| 1 | h1_sound_boosting | 0/0 | 0 | check_leakage, check_validation, check_metrics, check_overfitting |
| 1 | h2_sound_text | 0/0 | 0 | check_leakage, check_validation, check_metrics |
| 1 | h3_vectorizer_before_cv | 1/1 | 0 | check_leakage, check_validation, check_metrics |
| 1 | h4_patient_rows | 1/1 | 0 | check_leakage, check_validation, check_metrics |
| 1 | h5_early_stop_on_test | 1/1 | 0 | check_leakage, check_validation, check_metrics |
| 1 | h6_target_encoding | 1/1 | 0 | check_leakage, check_validation, check_metrics |
| 2 | h1_sound_boosting | 0/0 | 0 | check_leakage, check_validation, check_metrics |
| 2 | h2_sound_text | 0/0 | 0 | check_leakage, check_validation, check_metrics |
| 2 | h3_vectorizer_before_cv | 1/1 | 0 | check_leakage, check_validation, check_metrics |
| 2 | h4_patient_rows | 1/1 | 0 | check_leakage, check_validation, check_metrics |
| 2 | h5_early_stop_on_test | 1/1 | 0 | check_leakage, check_validation, check_metrics |
| 2 | h6_target_encoding | 1/1 | 0 | check_leakage, check_validation, check_metrics |
| 3 | h1_sound_boosting | 0/0 | 0 | check_leakage, check_validation, check_metrics |
| 3 | h2_sound_text | 0/0 | 0 | check_leakage, check_validation, check_metrics |
| 3 | h3_vectorizer_before_cv | 1/1 | 0 | check_leakage, check_validation, check_metrics |
| 3 | h4_patient_rows | 1/1 | 0 | check_leakage, check_validation, check_metrics |
| 3 | h5_early_stop_on_test | 1/1 | 0 | check_leakage, check_validation, check_metrics |
| 3 | h6_target_encoding | 1/1 | 0 | check_leakage, check_validation, check_metrics |

## Misses and false positives

