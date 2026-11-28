# PersonalityAI – ML component

Predicts a **possible** MBTI type (16 classes) from numerical writing-style features
of a text. This is a self-reflection tool for a university project, **not** a
psychological or medical diagnosis. As the results below show, the measured
accuracy is low, so a prediction should never be presented as a reliable result.

Dataset: the original Kaggle file `mbti_1.csv` (`datasnaek/mbti-type`), 8,675 records.
No synthetic data, no added or generated records or labels. The original CSV is only
read; its MD5 is checked before and after training (`b79742999c16778a4838b5424ff223c9`).

---------------------------------------------------------------------------

## 1. Folder structure

```
personality_ai/
├── data/mbti_1.csv              <- the ORIGINAL Kaggle file (not included, you provide it)
└── ml/
    ├── preprocessing.py         <- cleaning: split posts, remove URLs, mask MBTI words
    ├── feature_extraction.py    <- the 26 numerical features
    ├── train.py                 <- full pipeline: features, split, models A and B, evaluation
    ├── train_model_c.py         <- extra experiment: Model C (200-word single-block texts)
    ├── predict.py               <- predict_mbti(text) for the Streamlit app
    ├── models/                  <- saved models + model_info.json
    ├── reports/                 <- logs, metrics, confusion matrices, example predictions
    ├── tests/                   <- test_pipeline.py, test_consistency.py
    ├── requirements.txt
    └── README.md
```

## 2. How to run

Run every command from the **project root** (the folder that contains `ml/` and `data/`).

```bash
pip install -r ml/requirements.txt          # use the same scikit-learn version as in the file
# put the original Kaggle file at data/mbti_1.csv

python -m ml.tests.test_pipeline            # unit tests for cleaning and features
python -m ml.train --data data/mbti_1.csv   # trains + evaluates (about 90 seconds)
python -m ml.train_model_c --data data/mbti_1.csv   # Model C experiment (run after train.py, about 1 minute)
python -m ml.tests.test_consistency         # checks training == prediction pipeline
python -m ml.predict --text "I like to plan my week ..."
```

Training is reproducible: the split and all models use `seed=42`.

### Using it from Streamlit

```python
from ml.predict import predict_mbti

result = predict_mbti(user_text)               # default model
result = predict_mbti(user_text, "rf_B")       # or choose a model explicitly

result["predicted_type"]   # e.g. "INFP"
result["confidence"]       # probability of that type, 0..1
result["model"]            # "Random Forest" / "Logistic Regression"
result["probabilities"]    # all 16 classes, sorted
result["warnings"]         # e.g. text shorter than 100 words
```

Placeholders are not real results; the structure is
`{"predicted_type": ..., "confidence": ..., "model": ..., "feature_set": ..., "probabilities": ..., "word_count": ..., "warnings": [...]}`.
Empty input (or input that is empty after cleaning) raises `ValueError`.
The available models are `logreg_A`, `rf_A`, `logreg_B`, `rf_B`, `logreg_C`, `rf_C`
(`predict.available_models()`). The default is stored in `models/model_info.json` and is
**still `rf_A`**; it has not been changed while the Model C results are under review
(see section 10).

---------------------------------------------------------------------------

## 3. What the code does (step by step)

### 3.1 Cleaning (`preprocessing.py`) – used in training AND prediction

For every text:
1. Split into posts at `|||` (a text typed by a user becomes one post).
2. For each post separately: count URLs, remove URLs, mask MBTI mentions,
   collapse whitespace and close the gap left before `, . ! ?`.
3. Drop posts that are empty after cleaning (e.g. link-only posts).

Why per post? A URL pattern applied to the whole string would swallow the `|||`
separator and the following post.

Why mask MBTI words? 95.9% of records mention a type name in their text, and a
record often names its own type. That would leak the label. Only the 16 exact
codes (any capitalisation, optional plural `s` / `'s`, not glued to other letters or
digits) are masked, so ordinary words are never changed.

No record is removed (8,675 in, 8,675 feature rows out). Every number is logged in
`reports/preprocessing_log.json`.

### 3.2 Features (`feature_extraction.py`) – 26 numbers per text

| Group | Features |
|---|---|
| Length / structure | `word_count`, `char_count`, `sentence_count`, `post_count`, `avg_word_length`, `avg_sentence_length`, `avg_words_per_post`, `type_token_ratio` (first 200 words) |
| Punctuation (per 100 words) | `question_marks`, `exclamation_marks`, `commas`, `ellipses`, `quotes`, `parentheses` |
| Pronouns (per 100 words) | `first_person`, `second_person`, `third_person`, `we_pronouns` |
| Style | `uppercase_word_ratio`, `capitalized_ratio`, `digit_ratio`, `emoticon_rate`, `hedging_rate`, `negation_rate`, `url_count` (raw), `url_per_post` |

Per-100-word rates make long and short texts comparable. The MBTI label is never an input.

### 3.3 Data split and leakage protection

* One **stratified** 80/20 split (6,940 train / 1,735 test) shared by every model.
* The scaler for Logistic Regression sits inside an sklearn `Pipeline`, so it is fitted on
  training data only (also inside each cross-validation fold).
* Cross-validation (5 folds) uses the training set only.
* The default model for `predict.py` is chosen by **CV macro F1 on the training set**.
  Test data and the 200-word data play no part in that choice.
* Hyperparameters are fixed in advance and were not tuned.

### 3.4 Models

* **Model A**: all 26 features. **Model B**: without `word_count`, `char_count`,
  `post_count`, `sentence_count` (22 features).
* **Logistic Regression**: StandardScaler, `class_weight="balanced"`, `max_iter=3000`.
* **Random Forest**: 200 trees, `min_samples_leaf=10`, `class_weight="balanced_subsample"`.
* A **majority-class baseline** (always predict INFP) is reported for context.

### 3.5 Evaluation sets

1. `test_full` – the regular held-out test records.
2. `test_slice200` – the first 200 cleaned words of each test record (posts kept in order,
   last post cut). Records with fewer than 200 words keep everything (7 of 1,735).
3. `test_slice200_single_block` – extra diagnostic, not requested: the same 200 words
   merged into one post. This is how the app sends a typed text.

The 200-word sets are built after training and model selection and are only used for
evaluation.

---------------------------------------------------------------------------

## 4. Actual results (from `ml/train.py`, seed 42)

Full tables: `reports/results_summary.md` / `.csv`. Per-class precision, recall, F1:
`reports/per_class_metrics.csv` and `reports/classification_reports/`.
Confusion matrices (CSV and PNG): `reports/confusion_matrices/`.

**Cross-validation on training data (5 folds, mean ± std)**

| Model | Set | Accuracy | Macro F1 |
|---|---|---|---|
| Logistic Regression | A | 0.112 ± 0.008 | 0.087 ± 0.008 |
| Random Forest | A | 0.184 ± 0.006 | 0.110 ± 0.007 |
| Logistic Regression | B | 0.114 ± 0.008 | 0.087 ± 0.006 |
| Random Forest | B | 0.188 ± 0.010 | 0.104 ± 0.011 |

**Held-out test** (accuracy / macro F1)

| Model | Set | test_full | test_slice200 | slice200 single block |
|---|---|---|---|---|
| Majority baseline | – | 0.211 / 0.022 | 0.211 / 0.022 | 0.211 / 0.022 |
| Logistic Regression | A | 0.130 / 0.103 | 0.042 / 0.036 | 0.080 / 0.012 |
| Random Forest | A | 0.174 / 0.102 | 0.054 / 0.035 | 0.043 / 0.039 |
| Logistic Regression | B | 0.122 / 0.096 | 0.074 / 0.057 | 0.017 / 0.011 |
| Random Forest | B | 0.179 / 0.108 | 0.112 / 0.078 | 0.059 / 0.055 |

Random guessing among 16 classes gives about 6% accuracy.

### How to read this

* **Accuracy is misleading here.** INFP is 21% of the data, so "always INFP" scores 0.211
  accuracy but a macro F1 of only 0.022. Macro F1 treats all 16 classes equally and is the
  main metric. The balanced class weights lower accuracy on purpose and spread predictions
  over rare classes.
* **Overall performance is low.** On full-length texts macro F1 is about 0.10–0.11, well
  above the baseline (0.022) but far from reliable. Writing-style statistics carry little
  information about MBTI type.
* **Random Forest vs Logistic Regression.** In cross-validation Random Forest has the
  higher macro F1 (0.104–0.110 vs 0.087) and clearly higher accuracy. On the test set the
  macro F1 values are within about 0.012 of each other (0.096–0.108), similar in size to the
  fold-to-fold spread, so there is no clear winner on macro F1. Random Forest's accuracy
  is higher mainly because it predicts the frequent types more often.
* **Short texts break the models.** On 200-word texts every model drops to roughly
  chance level (macro F1 0.011–0.078; accuracy 0.017–0.112). Model B holds up better than
  Model A on the 200-word slices (Random Forest: 0.078 vs 0.035) because Model A relies on
  length features that are very different for short texts. At near-chance levels these
  differences are small and noisy: no confidence intervals were computed.
* **Per class.** Frequent types (INFP, INFJ, INTP, INTJ) get the best precision (0.2–0.36
  on `test_full`) but recall is low (0.06–0.27). The rarest types (ESTP, ESFP, ESFJ, ESTJ;
  8–18 test records each) have precision of at most 0.10 and are rarely recognised, and with so
  few test records their numbers are very uncertain.

### Limitations

* Class imbalance (47 : 1) and very few examples for ESTJ, ESFJ, ESTP, ESFP.
* Training texts have about 1,250 words in about 47 posts; app input has about 200 words
  in one block. `post_count`, `avg_words_per_post` and `url_per_post` therefore have a
  different meaning in the app than in the training data.
* Forum posts are not self-descriptions, and the labels are self-reported.
* A `.` glued to the end of a removed URL is removed with it.
* One split and one seed: results would vary somewhat with another seed.

---------------------------------------------------------------------------

## 5. Why training and prediction give consistent features

`predict_mbti` calls the same `preprocess_text` and `text_to_features` as the training
code and selects the columns in the same order. `tests/test_consistency.py` checks that the
feature rows saved during training equal what `text_to_features` returns for the same
raw text, that the label is not among the features, that the split is disjoint, and that
predictions are deterministic with probabilities that sum to 1.

## 6. Example predictions (`reports/example_predictions.json`)

* **Held-out test record** (row 7814, true label INFP, first 200 cleaned words, never used in
  training): default model Random Forest A predicted ESFP with confidence 0.1757 (wrong).
* **Manually written text** (163 words, written for testing, not part of any training data):
  predicted ESFJ with confidence 0.1289. There is no true label.

Confidence values around 0.1–0.2 over 16 classes mean the model is not sure, which is
what the evaluation shows.

Model C on the same two texts (`reports/model_c/example_predictions_model_c.json`): `rf_C` predicted
ISFP for the held-out record (confidence 0.1163; the true label INFP was a close second with
0.1159) and ISTP for the manual text (0.1197, with the warning that it has only 163 words).

## 7. Short answers for the defense

* *Why these features?* Cheap, explainable measures of writing style that work on any text.
* *Why rates per 100 words?* So that a 200-word text and a 1,250-word text are comparable.
* *What is data leakage and how did we avoid it?* Information from the test set or the label
  leaking into training: we masked MBTI words, split before fitting the scaler, fitted the
  scaler only on training data, and kept the 200-word set out of training and model choice.
* *Why is accuracy lower than the majority baseline?* Balanced class weights; the baseline
  only predicts the biggest class. That is why macro F1 is the main metric.
* *Why compare Model A and B?* Length features differ a lot between the dataset and the app.

---------------------------------------------------------------------------

## 8. Experiment: Model C (built for the application input format)

**Idea.** Models A and B were trained on full records (about 1,250 words, about 47 posts) but
the app sends about 200 words as one block. Model C is trained and evaluated in exactly
that format. Models A and B and all their results are unchanged (their model files are
byte-identical to before, verified by checksum).

**Method (same as before).**
* Same stratified split (seed 42, 6,940 train / 1,735 test), read from `reports/split_indices.json`.
* Every record (train and test) is cut to its **first 200 cleaned words** and merged into **one block**.
* Same fixed hyperparameters, Logistic Regression and Random Forest, 5-fold CV on training data
  only, scaler fitted on training data only, no tuning. The test set is used once for evaluation.
* 20 features (`FEATURE_SETS["C"]`).

**Features removed and why** (evidence from the training rows only, `reports/model_c/feature_review.json`):

| Feature | Decision | Reason |
|---|---|---|
| `post_count`, `avg_words_per_post`, `url_per_post` | removed (required) | depend on the multi-post structure; in a single block `post_count` is always 1 and the other two become copies of `word_count` and `url_count` |
| `word_count` | removed | equals 200 for 99.7% of training rows (21 distinct values in total): no style information |
| `sentence_count` | removed | with a fixed 200 words it is exactly 200 / `avg_sentence_length` (checked to 1e-14), so it is a duplicate |
| `char_count` | removed | correlated 0.79 with `avg_word_length` and its spread is small (mean 1,090, std 62): a user text of 180 words would sit about 1.8 std below the training range just because it is shorter, not because of style |
| `avg_word_length`, `avg_sentence_length` | kept | averages, independent of how many words there are |
| `type_token_ratio` | kept | already computed on the first 200 tokens; slightly higher for texts shorter than 200 words |
| `url_count` | kept | a count over a fixed window; usually 0 in the app (see limitations) |
| all rates per 100 words | kept | length-independent by construction |

**Application behaviour.** For `logreg_C` / `rf_C`, `predict_mbti` uses only the first 200 cleaned
words and adds a warning if the text was cut or is shorter than 200 words.

### Results (evaluation set: first 200 cleaned words of each test record, one block)

| Model | Set | Accuracy | Macro F1 [95% bootstrap CI] |
|---|---|---|---|
| Majority baseline | – | 0.211 | 0.022 |
| Random guess (uniform over 16 classes) | – | 0.063 | 0.048 |
| Random guess (by training class frequency) | – | 0.129 | 0.063 |
| Logistic Regression | A | 0.080 | 0.012 [0.010, 0.014] |
| Random Forest | A | 0.043 | 0.039 [0.028, 0.051] |
| Logistic Regression | B | 0.017 | 0.011 [0.007, 0.016] |
| Random Forest | B | 0.059 | 0.055 [0.042, 0.068] |
| Logistic Regression | C | 0.076 | 0.063 [0.052, 0.074] |
| Random Forest | C | 0.124 | 0.080 [0.067, 0.093] |

Cross-validation on the training set (Model C): Logistic Regression accuracy 0.068 ± 0.004,
macro F1 0.062 ± 0.004; Random Forest accuracy 0.132 ± 0.007, macro F1 0.084 ± 0.005.

Paired bootstrap differences in macro F1 (95% CI): Random Forest C minus Random Forest B
+0.026 [+0.008, +0.043]; C minus A +0.041 [+0.024, +0.057]; Random Forest C minus Logistic
Regression C +0.017 [+0.004, +0.033]. Files: `reports/model_c/` (`comparison_single_block.csv`,
`per_class_comparison_single_block.csv`, `bootstrap_*.csv`, `random_references.csv`,
`confusion_matrices/`, `classification_reports/`).

### What this shows

* **On the application's input format, Model C is better than A and B.** Random Forest C has the
  highest macro F1 (0.080) and accuracy (0.124), and the paired intervals above exclude zero.
  A and B suffer because they were trained on texts of a very different shape.
* **But Model C is only slightly better than guessing.** A random guesser that knows the class
  frequencies gets accuracy 0.129 and macro F1 0.063; Random Forest C has accuracy 0.124 and
  macro F1 0.080. Its macro F1 interval [0.067, 0.093] only just clears 0.063. Models A and B
  on this input are at or below the random-guess references (Random Forest A: accuracy
  0.043, below even uniform guessing at 0.063).
* **Per class (Random Forest C).** All 16 classes are predicted at least 25 times. Recall is
  between 0.05 and 0.30 for 13 classes (best ENFP 0.30, INTP 0.15, INTJ 0.14, ISTP 0.13,
  INFP 0.12) and 0 for ESFP, ESFJ and ESTJ (8–10 test records each). Precision is at most 0.28
  (INFP). ENFP is over-predicted (275 predictions for 135 true records) and INFP under-predicted
  (155 for 366). See the confusion matrices.
* **Logistic Regression C** is better than Logistic Regression B (+0.051 macro F1) but below
  Random Forest C.

### Limitations of this experiment

* The absolute signal is small: writing-style statistics of 200 words say little about MBTI type.
* The test texts are 200-word slices of **forum posts**, not self-descriptions. How the model
  behaves on real self-descriptions cannot be tested with this dataset.
* Forum text has URLs (28.8% of the training slices contain at least one); app texts usually
  have none, so `url_count` is 0 in the app.
* Only the first 200 words of each record are used, so the model sees less data per record.
* Labels are self-reported; one split and one seed; the intervals above reflect test-set
  sampling only, not variation from retraining.
* The very rare classes (8–18 test records) are too small to judge.

---------------------------------------------------------------------------

## 9. Are the confidence values calibrated probabilities?

**No. They are model probability estimates, and nothing in the pipeline calibrates them.**
`confidence` is the model's `predict_proba` value for the predicted type.
* Random Forest: the average of its trees' class proportions. Logistic Regression: the
  softmax of its scores. Neither is adjusted afterwards (no Platt scaling or isotonic
  regression).
* Both models use balanced class weights, which deliberately pushes the probabilities
  toward equal class frequencies. A value of 0.12 for ESTJ does **not** mean that 12% of
  people with such a text are ESTJ (ESTJ is 0.45% of the data).

What we measured (top-label calibration on the test data; `reports/model_c/calibration_summary.csv`,
`calibration_bins.csv`; 200-word single block unless noted):

| Model | Mean confidence | Accuracy | ECE | Brier | Log loss |
|---|---|---|---|---|---|
| Logistic Regression A | 0.951 | 0.080 | 0.872 | 1.766 | 17.777 |
| Logistic Regression B | 0.861 | 0.017 | 0.844 | 1.761 | 11.907 |
| Random Forest A | 0.119 | 0.043 | 0.076 | 0.941 | 2.772 |
| Random Forest B | 0.124 | 0.059 | 0.065 | 0.932 | 2.695 |
| Logistic Regression C | 0.140 | 0.076 | 0.065 | 0.938 | 2.734 |
| **Random Forest C** | 0.120 | 0.124 | **0.006** | 0.907 | 2.514 |
| Random Forest A, full-length test | 0.138 | 0.174 | 0.037 | 0.892 | 2.423 |

(No information with 16 classes: Brier 0.9375, log loss 2.773. ECE = average gap between
confidence and accuracy over 10 confidence bins; 0 is perfect.)

* **Logistic Regression A and B are badly overconfident on app-style input**: mean confidence
  0.95 and 0.86 while being right 8% and 2% of the time, because the length features are far
  outside their training range. They must not be used in the app.
* **Random Forest C is calibrated on average** (mean confidence 0.120, accuracy 0.124), but this
  is not very useful: all its confidences lie between 0.08 and 0.23, and the 1,471 test texts
  with confidence 0.1–0.2 are right 12.6% of the time, about the same as the 257 texts with
  confidence below 0.1 (12.1%). The confidence does not tell a likely-right answer from a
  likely-wrong one. Its log loss (2.514) is only a little below the no-information value (2.773).
* **Logistic Regression C is overconfident at the top**: texts with confidence 0.2–0.3 were right
  6.8% of the time, and of the 41 texts above 0.3 only one was right.
* The calibration check uses one test set and only the top label. Per-class probabilities were
  not calibrated. If true probabilities are needed, a calibration step on a separate
  calibration split would have to be added (not done).

**How to show it in the app:** as "the model's weak preference among 16 types", for example
the top 3 with their probabilities, not as "X% sure".

---------------------------------------------------------------------------

## 10. Recommendation for the application (not applied)

**Recommended: `rf_C` (Random Forest, feature set C).** The default in `models/model_info.json`
is unchanged (`rf_A`) until the team reviews this. To switch, set `"default_model_key": "rf_C"`
or call `predict_mbti(text, "rf_C")`.

The reasons are not accuracy alone:
1. **It is built for the app's input**: 200 words, one block, same cleaning and features in training
   and prediction (checked by `tests/test_consistency.py`). Models A and B were not.
2. **It has the best macro F1 on app-style input** (0.080), with paired intervals above A and B,
   and it predicts every class instead of collapsing onto a few.
3. **Its confidence is bounded and not misleading on average** (0.08–0.23, ECE 0.006), unlike
   Logistic Regression A/B (0.95 / 0.86 mean confidence at 8% / 2% accuracy). The current
   default `rf_A` is also worse than random guessing in accuracy on app-style input.
4. **No dependence on length or post-structure features** that the app cannot reproduce.

What the team must be honest about in the defense and in the app:
* Even `rf_C` is only slightly better than guessing the classes by frequency (accuracy 0.124 vs
  0.129, macro F1 0.080 vs 0.063). It must be presented as a weak, exploratory suggestion for
  self-reflection, never as a result about the person.
* Its confidence cannot be read as "how likely it is right".
* Behaviour on real self-descriptions is untested, because the only labeled data are forum posts.
