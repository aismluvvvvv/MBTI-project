# Evaluation results (measured by ml/train.py)

Train records: 6940, test records: 1735, seed 42.

## Cross-validation on the training set only (5-fold)

| Model | Feature set | CV accuracy | CV macro F1 |
|---|---|---|---|
| Logistic Regression | A | 0.112 ± 0.008 | 0.087 ± 0.008 |
| Random Forest | A | 0.184 ± 0.006 | 0.110 ± 0.007 |
| Logistic Regression | B | 0.114 ± 0.008 | 0.087 ± 0.006 |
| Random Forest | B | 0.188 ± 0.010 | 0.104 ± 0.011 |

## Held-out evaluation: test_full

| Model | Feature set | Accuracy | Macro F1 | Macro precision | Macro recall |
|---|---|---|---|---|---|
| Majority-class baseline | - | 0.211 | 0.022 | 0.013 | 0.062 |
| Logistic Regression | A | 0.130 | 0.103 | 0.133 | 0.141 |
| Random Forest | A | 0.174 | 0.102 | 0.104 | 0.115 |
| Logistic Regression | B | 0.122 | 0.096 | 0.125 | 0.129 |
| Random Forest | B | 0.179 | 0.108 | 0.108 | 0.121 |

## Held-out evaluation: test_slice200

| Model | Feature set | Accuracy | Macro F1 | Macro precision | Macro recall |
|---|---|---|---|---|---|
| Majority-class baseline | - | 0.211 | 0.022 | 0.013 | 0.062 |
| Logistic Regression | A | 0.042 | 0.036 | 0.142 | 0.077 |
| Random Forest | A | 0.054 | 0.035 | 0.068 | 0.086 |
| Logistic Regression | B | 0.074 | 0.057 | 0.092 | 0.071 |
| Random Forest | B | 0.112 | 0.078 | 0.101 | 0.105 |

## Held-out evaluation: test_slice200_single_block

| Model | Feature set | Accuracy | Macro F1 | Macro precision | Macro recall |
|---|---|---|---|---|---|
| Majority-class baseline | - | 0.211 | 0.022 | 0.013 | 0.062 |
| Logistic Regression | A | 0.080 | 0.012 | 0.012 | 0.062 |
| Random Forest | A | 0.043 | 0.039 | 0.104 | 0.101 |
| Logistic Regression | B | 0.017 | 0.011 | 0.019 | 0.076 |
| Random Forest | B | 0.059 | 0.055 | 0.108 | 0.071 |

<!-- MODEL C START -->

# Experiment: Model C (built for the application input format)

Trained and evaluated on the first 200 cleaned words of every record, merged into one block. Same split (seed 42), same fixed hyperparameters, 5-fold CV on the training set only. Models A and B above are unchanged. Full files: `reports/model_c/`.

Features (20): avg_word_length, avg_sentence_length, type_token_ratio, question_marks, exclamation_marks, commas, ellipses, quotes, parentheses, first_person, second_person, third_person, we_pronouns, uppercase_word_ratio, capitalized_ratio, digit_ratio, emoticon_rate, hedging_rate, negation_rate, url_count.

Excluded: post_count, avg_words_per_post, url_per_post, word_count, sentence_count, char_count (see `reports/model_c/feature_review.json`).

## Model C cross-validation (training set only)

| Model | CV accuracy | CV macro F1 |
|---|---|---|
| Logistic Regression C | 0.068 ± 0.004 | 0.062 ± 0.004 |
| Random Forest C | 0.132 ± 0.007 | 0.084 ± 0.005 |

## Held-out comparison on test_slice200_single_block (the application's input format)

| Model | Feature set | Accuracy | Macro F1 | Macro precision | Macro recall |
|---|---|---|---|---|---|
| Majority-class baseline | - | 0.211 | 0.022 | 0.013 | 0.062 |
| Logistic Regression | A | 0.080 | 0.012 | 0.012 | 0.062 |
| Random Forest | A | 0.043 | 0.039 | 0.104 | 0.101 |
| Logistic Regression | B | 0.017 | 0.011 | 0.019 | 0.076 |
| Random Forest | B | 0.059 | 0.055 | 0.108 | 0.071 |
| Logistic Regression | C | 0.076 | 0.063 | 0.108 | 0.086 |
| Random Forest | C | 0.124 | 0.080 | 0.086 | 0.092 |

## Calibration of the predicted probabilities (top-label confidence)

| Eval set | Model | Mean confidence | Top-1 accuracy | ECE (10 bins) | Brier | Log loss |
|---|---|---|---|---|---|---|
| test_slice200_single_block | logreg_A | 0.951 | 0.080 | 0.872 | 1.766 | 17.777 |
| test_slice200_single_block | rf_A | 0.119 | 0.043 | 0.076 | 0.941 | 2.772 |
| test_slice200_single_block | logreg_B | 0.861 | 0.017 | 0.844 | 1.761 | 11.907 |
| test_slice200_single_block | rf_B | 0.124 | 0.059 | 0.065 | 0.932 | 2.695 |
| test_slice200_single_block | logreg_C | 0.140 | 0.076 | 0.065 | 0.938 | 2.734 |
| test_slice200_single_block | rf_C | 0.120 | 0.124 | 0.006 | 0.907 | 2.514 |
| test_full | logreg_A | 0.170 | 0.130 | 0.042 | 0.930 | 2.689 |
| test_full | rf_A | 0.138 | 0.174 | 0.037 | 0.892 | 2.423 |
| test_full | logreg_B | 0.165 | 0.122 | 0.043 | 0.928 | 2.685 |
| test_full | rf_B | 0.136 | 0.179 | 0.043 | 0.892 | 2.426 |

## Random-guess references on the same test set (mean of 200 random draws)

| Reference | Accuracy | Macro F1 |
|---|---|---|
| random_uniform_16_classes | 0.063 | 0.048 |
| random_by_training_class_frequency | 0.129 | 0.063 |

## Bootstrap 95% intervals on the test set (1,000 resamples)

| Model | Accuracy [95% CI] | Macro F1 [95% CI] |
|---|---|---|
| logreg_A | 0.080 [0.067, 0.092] | 0.012 [0.010, 0.014] |
| rf_A | 0.043 [0.034, 0.053] | 0.039 [0.028, 0.051] |
| logreg_B | 0.017 [0.011, 0.023] | 0.011 [0.007, 0.016] |
| rf_B | 0.059 [0.049, 0.070] | 0.055 [0.042, 0.068] |
| logreg_C | 0.076 [0.063, 0.089] | 0.063 [0.052, 0.074] |
| rf_C | 0.124 [0.108, 0.141] | 0.080 [0.067, 0.093] |

Paired bootstrap differences (same resampled test records for both models):

| Comparison | Macro F1 difference [95% CI] | Accuracy difference [95% CI] |
|---|---|---|
| rf_C minus rf_B | +0.026 [+0.008, +0.043] | +0.065 [+0.047, +0.082] |
| rf_C minus rf_A | +0.041 [+0.024, +0.057] | +0.081 [+0.064, +0.099] |
| rf_C minus logreg_C | +0.017 [+0.004, +0.033] | +0.049 [+0.032, +0.066] |
| logreg_C minus logreg_B | +0.051 [+0.039, +0.062] | +0.059 [+0.046, +0.073] |
| rf_B minus rf_A | +0.016 [+0.001, +0.031] | +0.016 [+0.003, +0.029] |

Reference for 16 classes with no information: Brier 0.9375, log loss 2.773, accuracy about 0.0625. Per-class precision/recall: `reports/model_c/per_class_comparison_single_block.csv`; confusion matrices: `reports/model_c/confusion_matrices/`.
