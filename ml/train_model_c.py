"""
train_model_c.py
================
Extra experiment: Model C, built for the real application input
(about 200 words typed as ONE block of text).

    python -m ml.train_model_c --data data/mbti_1.csv

Rules followed
--------------
* Models A and B and all their results are NOT touched (nothing is retrained or
  overwritten; new files go to ml/reports/model_c/ and models/*_C.joblib).
* Same stratified split as before (read from reports/split_indices.json, seed 42).
* For EVERY record (train and test) the text is cut to its first 200 cleaned words
  and merged into one block (preprocess_text(..., max_words=200, single_block=True)).
* 20 features: the 26 minus post_count, avg_words_per_post, url_per_post (multi-post
  structure) and word_count, sentence_count, char_count (no style information in a
  fixed 200-word window; see reports/model_c/feature_review.json).
* Same method as before: Logistic Regression + Random Forest with the SAME fixed
  hyperparameters, 5-fold CV on the training set only, no tuning, scaler fitted on
  training data only.  The test set is used once, for evaluation.
* models/model_info.json gets two new entries; its default model is NOT changed.
* Also measures how well the predicted probabilities are calibrated (A, B and C).
"""

import argparse
import json
import logging
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import classification_report, confusion_matrix, log_loss
from sklearn.model_selection import StratifiedKFold, cross_validate

from .feature_extraction import FEATURE_NAMES, FEATURE_SETS, MODEL_C_EXCLUDED, text_to_features
from .train import MODEL_LABELS, build_model, md5_of, metrics_row, save_confusion_png

log = logging.getLogger("model_c")
MAX_WORDS = 200
MARK_START = "<!-- MODEL C START -->"


def calibration_stats(y_true, proba, classes, n_bins=10):
    """Top-label calibration: does 'confidence 0.3' really mean right 30% of the time?"""
    classes = np.array(classes)
    conf = proba.max(axis=1)
    correct = (classes[proba.argmax(axis=1)] == y_true).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    bins, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & ((conf < hi) | (hi == 1.0))
        if m.sum():
            gap = abs(correct[m].mean() - conf[m].mean())
            ece += gap * m.sum() / len(conf)
            bins.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": int(m.sum()),
                         "mean_confidence": conf[m].mean(), "accuracy": correct[m].mean()})
    onehot = (classes[None, :] == y_true[:, None]).astype(float)
    return {
        "mean_confidence": conf.mean(), "top1_accuracy": correct.mean(),
        "ece_10bins": ece,
        "brier": float(((proba - onehot) ** 2).sum(axis=1).mean()),
        "log_loss": log_loss(y_true, proba, labels=list(classes)),
        "min_confidence": conf.min(), "max_confidence": conf.max(),
    }, bins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/mbti_1.csv")
    ap.add_argument("--cv-folds", type=int, default=5)
    args = ap.parse_args()

    root = Path(__file__).resolve().parent
    models_dir, reports_dir = root / "models", root / "reports"
    out = reports_dir / "model_c"
    (out / "confusion_matrices").mkdir(parents=True, exist_ok=True)
    (out / "classification_reports").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.StreamHandler(), logging.FileHandler(out / "model_c_log.txt", mode="w")])
    t0 = time.time()

    # --- load data (read-only) and the EXISTING split ----------------------
    data_path = Path(args.data).resolve()
    md5_before = md5_of(data_path)
    info = json.loads((models_dir / "model_info.json").read_text())
    assert md5_before == info["dataset_md5"], "CSV differs from the one used for Models A/B"
    df = pd.read_csv(data_path)
    split = json.loads((reports_dir / "split_indices.json").read_text())
    seed = split["seed"]
    train_idx, test_idx = np.array(split["train_idx"]), np.array(split["test_idx"])
    assert seed == 42 and len(train_idx) + len(test_idx) == len(df) and not set(train_idx) & set(test_idx)
    y_all = df["type"].to_numpy()
    y_train, y_test = y_all[train_idx], y_all[test_idx]
    classes = info["classes"]
    log.info("Existing split loaded: train=%d test=%d seed=%d", len(train_idx), len(test_idx), seed)

    # --- 200-word single-block features for EVERY record --------------------
    X_all = pd.DataFrame([text_to_features(t, max_words=MAX_WORDS, single_block=True) for t in df["posts"]],
                         columns=FEATURE_NAMES)
    feat_out = X_all.copy()
    feat_out.insert(0, "type", y_all)
    feat_out.to_csv(out / "features_slice200_single_block.csv", index_label="row_index")
    log.info("Built %d x %d slice features (first %d cleaned words, one block)", *X_all.shape, MAX_WORDS)

    # --- feature review, TRAINING rows only ---------------------------------
    Xtr = X_all.iloc[train_idx]
    review = {
        "rows_used": "training rows only",
        "word_count_equals_200_share": float((Xtr.word_count == MAX_WORDS).mean()),
        "word_count_unique_values": int(Xtr.word_count.nunique()),
        "sentence_count_x_avg_sentence_length_equals_word_count_max_abs_diff":
            float((Xtr.sentence_count * Xtr.avg_sentence_length - Xtr.word_count).abs().max()),
        "corr_char_count_avg_word_length": float(Xtr.char_count.corr(Xtr.avg_word_length)),
        "char_count_mean": float(Xtr.char_count.mean()), "char_count_std": float(Xtr.char_count.std()),
        "post_count_unique_values": sorted(Xtr.post_count.unique().tolist()),
        "url_count_share_of_records_with_urls": float((Xtr.url_count > 0).mean()),
        "excluded": MODEL_C_EXCLUDED, "retained": FEATURE_SETS["C"],
    }
    (out / "feature_review.json").write_text(json.dumps(review, indent=2))
    log.info("Feature review: %s", json.dumps(review))

    # --- Model C: CV on train only, then fit --------------------------------
    cols = FEATURE_SETS["C"]
    X_train, X_test = X_all.iloc[train_idx][cols], X_all.iloc[test_idx][cols]
    cv = StratifiedKFold(n_splits=args.cv_folds, shuffle=True, random_state=seed)
    fitted, cv_rows = {}, []
    for kind in ("logreg", "rf"):
        key = f"{kind}_C"
        pipe = build_model(kind, seed)  # identical fixed hyperparameters as for A and B
        res = cross_validate(pipe, X_train, y_train, cv=cv, n_jobs=1,
                             scoring={"accuracy": "accuracy", "macro_f1": "f1_macro"})
        cv_rows.append({"model_key": key, "model": MODEL_LABELS[kind], "feature_set": "C",
                        "cv_accuracy_mean": res["test_accuracy"].mean(), "cv_accuracy_std": res["test_accuracy"].std(),
                        "cv_macro_f1_mean": res["test_macro_f1"].mean(), "cv_macro_f1_std": res["test_macro_f1"].std()})
        pipe.fit(X_train, y_train)
        fitted[key] = pipe
        joblib.dump(pipe, models_dir / f"{key}.joblib", compress=3)
        r = cv_rows[-1]
        log.info("%-9s CV(train only): acc=%.4f±%.4f macroF1=%.4f±%.4f", key, r["cv_accuracy_mean"],
                 r["cv_accuracy_std"], r["cv_macro_f1_mean"], r["cv_macro_f1_std"])
    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(out / "cv_results_model_c.csv", index=False)

    # register C in model_info.json WITHOUT touching A/B or the default
    for key in fitted:
        info["models"][key] = {"model": MODEL_LABELS[key.split("_")[0]], "feature_set": "C",
                               "features": FEATURE_SETS["C"], "max_words": MAX_WORDS}
    info["model_c_note"] = ("Models *_C expect the first 200 cleaned words as one block; "
                            "predict.py applies this automatically. default_model_key unchanged.")
    (models_dir / "model_info.json").write_text(json.dumps(info, indent=2))
    log.info("model_info.json: added logreg_C / rf_C; default_model_key still %s", info["default_model_key"])

    # --- evaluation on the 200-word single-block test set -------------------
    SET = "test_slice200_single_block"
    summary_rows, per_class_rows, cal_rows, cal_bins = [], [], [], []
    dummy = DummyClassifier(strategy="most_frequent").fit(X_all.iloc[train_idx][FEATURE_NAMES], y_train)
    summary_rows.append({"eval_set": SET, "model_key": "baseline_majority", "model": "Majority-class baseline",
                         "feature_set": "-", **metrics_row(y_test, dummy.predict(X_all.iloc[test_idx][FEATURE_NAMES]))})

    # A and B are reloaded (not retrained); check they reproduce the stored results
    stored = pd.read_csv(reports_dir / "results_summary.csv")
    all_models = {k: joblib.load(models_dir / f"{k}.joblib") for k in ("logreg_A", "rf_A", "logreg_B", "rf_B")}
    all_models.update(fitted)
    probas, preds = {}, {}
    for key, pipe in all_models.items():
        fs = key.split("_")[1]
        Xe = X_all.iloc[test_idx][FEATURE_SETS[fs]]
        proba = pipe.predict_proba(Xe)
        pred = np.array(pipe.classes_)[proba.argmax(axis=1)]
        probas[(key, SET)] = proba
        preds[key] = pred
        m = metrics_row(y_test, pred)
        if fs in ("A", "B"):  # reproducibility check against the stored Model A/B results
            ref = stored[(stored.model_key == key) & (stored.eval_set == SET)].iloc[0]
            assert abs(ref.macro_f1 - m["macro_f1"]) < 1e-9 and abs(ref.accuracy - m["accuracy"]) < 1e-9, key
        summary_rows.append({"eval_set": SET, "model_key": key, "model": MODEL_LABELS[key.split("_")[0]],
                             "feature_set": fs, **m})
        rep = classification_report(y_test, pred, labels=classes, output_dict=True, zero_division=0)
        for c in classes:
            per_class_rows.append({"eval_set": SET, "model_key": key, "class": c, "precision": rep[c]["precision"],
                                   "recall": rep[c]["recall"], "f1": rep[c]["f1-score"], "support": int(rep[c]["support"])})
        if fs == "C":
            cm = confusion_matrix(y_test, pred, labels=classes)
            pd.DataFrame(cm, index=classes, columns=classes).to_csv(out / "confusion_matrices" / f"{key}__{SET}.csv")
            save_confusion_png(cm, classes, f"{MODEL_LABELS[key.split('_')[0]]} (feature set C) - {SET}",
                               out / "confusion_matrices" / f"{key}__{SET}.png")
            (out / "classification_reports" / f"{key}__{SET}.txt").write_text(
                classification_report(y_test, pred, labels=classes, zero_division=0, digits=3))
        st, bins = calibration_stats(y_test, proba, classes)
        cal_rows.append({"eval_set": SET, "model_key": key, **st})
        cal_bins += [{"eval_set": SET, "model_key": key, **b} for b in bins]

    # calibration of A and B on the regular full-length test set too (for context)
    X_full_test = pd.read_csv(reports_dir / "features_full.csv", index_col="row_index").iloc[test_idx]
    for key in ("logreg_A", "rf_A", "logreg_B", "rf_B"):
        fs = key.split("_")[1]
        proba = all_models[key].predict_proba(X_full_test[FEATURE_SETS[fs]])
        st, bins = calibration_stats(y_test, proba, classes)
        cal_rows.append({"eval_set": "test_full", "model_key": key, **st})
        cal_bins += [{"eval_set": "test_full", "model_key": key, **b} for b in bins]

    # --- random-guess references (measured, 200 random draws each) -----------
    rng = np.random.default_rng(seed)
    priors = pd.Series(y_train).value_counts(normalize=True).reindex(classes).to_numpy()
    rand_rows = []
    for name, p_ in (("random_uniform_16_classes", np.full(len(classes), 1 / len(classes))),
                     ("random_by_training_class_frequency", priors)):
        ms = [metrics_row(y_test, rng.choice(classes, size=len(y_test), p=p_)) for _ in range(200)]
        rand_rows.append({"reference": name, "accuracy": np.mean([m["accuracy"] for m in ms]),
                          "macro_f1": np.mean([m["macro_f1"] for m in ms]),
                          "macro_f1_std_over_draws": np.std([m["macro_f1"] for m in ms])})
    rand_df = pd.DataFrame(rand_rows)
    rand_df.to_csv(out / "random_references.csv", index=False)

    # --- bootstrap 95% intervals on the test set (evaluation only, no tuning) --
    from sklearn.metrics import accuracy_score as _acc, f1_score as _f1
    n_boot = 1000
    boot_idx = [rng.integers(0, len(y_test), len(y_test)) for _ in range(n_boot)]
    boot = {k: {"acc": np.empty(n_boot), "f1": np.empty(n_boot)} for k in preds}
    for b, ix in enumerate(boot_idx):
        for k, pr in preds.items():
            boot[k]["acc"][b] = _acc(y_test[ix], pr[ix])
            boot[k]["f1"][b] = _f1(y_test[ix], pr[ix], labels=classes, average="macro", zero_division=0)
    ci_rows = []
    for k in preds:
        ci_rows.append({"model_key": k,
                        "accuracy_ci95_low": np.percentile(boot[k]["acc"], 2.5), "accuracy_ci95_high": np.percentile(boot[k]["acc"], 97.5),
                        "macro_f1_ci95_low": np.percentile(boot[k]["f1"], 2.5), "macro_f1_ci95_high": np.percentile(boot[k]["f1"], 97.5)})
    ci_df = pd.DataFrame(ci_rows)
    ci_df.to_csv(out / "bootstrap_ci_single_block.csv", index=False)
    diff_rows = []
    for a_, b_ in (("rf_C", "rf_B"), ("rf_C", "rf_A"), ("rf_C", "logreg_C"), ("logreg_C", "logreg_B"), ("rf_B", "rf_A")):
        d = boot[a_]["f1"] - boot[b_]["f1"]
        da = boot[a_]["acc"] - boot[b_]["acc"]
        diff_rows.append({"comparison": f"{a_} minus {b_}", "macro_f1_diff": float(np.mean(d)),
                          "macro_f1_diff_ci95_low": np.percentile(d, 2.5), "macro_f1_diff_ci95_high": np.percentile(d, 97.5),
                          "accuracy_diff": float(np.mean(da)),
                          "accuracy_diff_ci95_low": np.percentile(da, 2.5), "accuracy_diff_ci95_high": np.percentile(da, 97.5)})
    diff_df = pd.DataFrame(diff_rows)
    diff_df.to_csv(out / "bootstrap_paired_differences.csv", index=False)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / "comparison_single_block.csv", index=False)
    per_class = pd.DataFrame(per_class_rows)
    per_class.to_csv(out / "per_class_comparison_single_block.csv", index=False)
    cal = pd.DataFrame(cal_rows)
    cal.to_csv(out / "calibration_summary.csv", index=False)
    pd.DataFrame(cal_bins).to_csv(out / "calibration_bins.csv", index=False)

    # --- markdown section appended to results_summary.md (idempotent) --------
    L = [MARK_START, "", "# Experiment: Model C (built for the application input format)", "",
         "Trained and evaluated on the first 200 cleaned words of every record, merged into one block. "
         "Same split (seed 42), same fixed hyperparameters, 5-fold CV on the training set only. "
         "Models A and B above are unchanged. Full files: `reports/model_c/`.", "",
         f"Features (20): {', '.join(FEATURE_SETS['C'])}.", "",
         f"Excluded: {', '.join(MODEL_C_EXCLUDED)} (see `reports/model_c/feature_review.json`).", "",
         "## Model C cross-validation (training set only)", "",
         "| Model | CV accuracy | CV macro F1 |", "|---|---|---|"]
    for r in cv_rows:
        L.append(f"| {r['model']} C | {r['cv_accuracy_mean']:.3f} ± {r['cv_accuracy_std']:.3f} | "
                 f"{r['cv_macro_f1_mean']:.3f} ± {r['cv_macro_f1_std']:.3f} |")
    L += ["", f"## Held-out comparison on {SET} (the application's input format)", "",
          "| Model | Feature set | Accuracy | Macro F1 | Macro precision | Macro recall |", "|---|---|---|---|---|---|"]
    for _, r in summary.iterrows():
        L.append(f"| {r['model']} | {r['feature_set']} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} | "
                 f"{r['macro_precision']:.3f} | {r['macro_recall']:.3f} |")
    L += ["", "## Calibration of the predicted probabilities (top-label confidence)", "",
          "| Eval set | Model | Mean confidence | Top-1 accuracy | ECE (10 bins) | Brier | Log loss |",
          "|---|---|---|---|---|---|---|"]
    for _, r in cal.iterrows():
        L.append(f"| {r['eval_set']} | {r['model_key']} | {r['mean_confidence']:.3f} | {r['top1_accuracy']:.3f} | "
                 f"{r['ece_10bins']:.3f} | {r['brier']:.3f} | {r['log_loss']:.3f} |")
    L += ["", "## Random-guess references on the same test set (mean of 200 random draws)", "",
          "| Reference | Accuracy | Macro F1 |", "|---|---|---|"]
    for _, r in rand_df.iterrows():
        L.append(f"| {r['reference']} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} |")
    L += ["", "## Bootstrap 95% intervals on the test set (1,000 resamples)", "",
          "| Model | Accuracy [95% CI] | Macro F1 [95% CI] |", "|---|---|---|"]
    for _, r in ci_df.iterrows():
        L.append(f"| {r['model_key']} | {summary[summary.model_key == r['model_key']].accuracy.iloc[0]:.3f} "
                 f"[{r['accuracy_ci95_low']:.3f}, {r['accuracy_ci95_high']:.3f}] | "
                 f"{summary[summary.model_key == r['model_key']].macro_f1.iloc[0]:.3f} "
                 f"[{r['macro_f1_ci95_low']:.3f}, {r['macro_f1_ci95_high']:.3f}] |")
    L += ["", "Paired bootstrap differences (same resampled test records for both models):", "",
          "| Comparison | Macro F1 difference [95% CI] | Accuracy difference [95% CI] |", "|---|---|---|"]
    for _, r in diff_df.iterrows():
        L.append(f"| {r['comparison']} | {r['macro_f1_diff']:+.3f} [{r['macro_f1_diff_ci95_low']:+.3f}, {r['macro_f1_diff_ci95_high']:+.3f}] | "
                 f"{r['accuracy_diff']:+.3f} [{r['accuracy_diff_ci95_low']:+.3f}, {r['accuracy_diff_ci95_high']:+.3f}] |")
    L += ["", f"Reference for 16 classes with no information: Brier 0.9375, log loss {np.log(16):.3f}, "
              "accuracy about 0.0625. Per-class precision/recall: `reports/model_c/per_class_comparison_single_block.csv`; "
              "confusion matrices: `reports/model_c/confusion_matrices/`.", ""]
    rs = reports_dir / "results_summary.md"
    base = rs.read_text().split(MARK_START)[0].rstrip("\n")
    rs.write_text(base + "\n\n" + "\n".join(L))
    log.info("\n%s", "\n".join(L))

    assert md5_of(data_path) == md5_before, "ORIGINAL CSV CHANGED!"
    log.info("Original CSV unchanged (MD5 %s). Done in %.0fs.", md5_before, time.time() - t0)


if __name__ == "__main__":
    main()
