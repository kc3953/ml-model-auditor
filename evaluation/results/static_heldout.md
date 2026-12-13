# Evaluation: static checks only

| Measure | Value |
|---|---|
| date | 2026-12-13 |
| benchmark | held-out |
| mode | static checks only |
| audits | 6 |
| precision | 1.0 |
| recall | 0.5 |
| true_positives | 2 |
| false_positives | 0 |
| missed | 2 |
| completion_rate | 1.0 |

| Run | Case | Found | False positives | Tools called |
|---|---|---|---|---|
| 1 | h1_sound_boosting | 0/0 | 0 | check_leakage, check_validation, check_overfitting, check_metrics |
| 1 | h2_sound_text | 0/0 | 0 | check_leakage, check_validation, check_overfitting, check_metrics |
| 1 | h3_vectorizer_before_cv | 1/1 | 0 | check_leakage, check_validation, check_overfitting, check_metrics |
| 1 | h4_patient_rows | 0/1 | 0 | check_leakage, check_validation, check_overfitting, check_metrics |
| 1 | h5_early_stop_on_test | 1/1 | 0 | check_leakage, check_validation, check_overfitting, check_metrics |
| 1 | h6_target_encoding | 0/1 | 0 | check_leakage, check_validation, check_overfitting, check_metrics |

## Misses and false positives

- Run 1, h4_patient_rows, missed: Same patient in train and test
- Run 1, h6_target_encoding, missed: Target encoding before CV
