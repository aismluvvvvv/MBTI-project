"""
train.py
========
Full ML pipeline for PersonalityAI.  Run from the project root:

    python -m ml.train --data data/mbti_1.csv

What it does (in order)
-----------------------
 1. Reads the ORIGINAL Kaggle CSV (read-only) and checks its MD5 before/after.
 2. Cleans every record (ml/preprocessing.py) and extracts 26 features
    (ml/feature_extraction.py).  Logs every preprocessing step.
 3. Makes ONE stratified train/test split, shared by all models.
 4. Model A = all 26 features, Model B = without the 4 length-only features.
    Each is trained with Logistic Regression and Random Forest
    (4 models in total).  Scalers are fitted on TRAINING data only
    (they sit inside an sklearn Pipeline).
 5. 5-fold cross-validation on the TRAINING set only -> picks the default
    model used by predict.py.  The test set is not used for this choice.
 6. Evaluates on:
      - test_full                  : the regular held-out test records
      - test_slice200              : first 200 cleaned words of each test record
      - test_slice200_single_block : same 200 words merged into ONE block
                                     (extra diagnostic that mimics app input)
    The 200-word sets are created AFTER training and model selection and are
    never used for training, feature selection or hyperparameter tuning.
 7. Saves models, logs, metrics, confusion matrices and a summary.
"""

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,  # noqa: E402
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from .feature_extraction import FEATURE_NAMES, FEATURE_SETS, extract_features, text_to_features  # noqa: E402
from .preprocessing import MBTI_TYPES, preprocess_text  # noqa: E402

log = logging.getLogger("train")

MODEL_LABELS = {"logreg": "Logistic Regression", "rf": "Random Forest"}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_model(kind: str, seed: int) -> Pipeline:
    """Fixed hyperparameters (chosen before seeing any result, not tuned)."""
    if kind == "logreg":
        return Pipeline([
            ("scaler", StandardScaler()),  # fitted only on the training data
            ("clf", LogisticRegression(max_iter=3000, class_weight="balanced", random_state=seed)),
        ])
    if kind == "rf":
        return Pipeline([
            ("clf", RandomForestClassifier(n_estimators=200, min_samples_leaf=10,
                                           class_weight="balanced_subsample",
                                           random_state=seed, n_jobs=1)),
        ])
    raise ValueError(kind)


def metrics_row(y_true, y_pred) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
    }


def save_confusion_png(cm, classes, title, path):
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    row_sums = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=90, fontsize=8)
    ax.set_yticklabels(classes, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=10)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j]:
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=6,
                        color="white" if norm[i, j] > 0.5 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def preprocessing_log(df: pd.DataFrame, pres: list, md5_before: str) -> dict:
    """Counts for every preprocessing step (all measured, none estimated)."""
    n = len(df)
    raw_words = df["posts"].str.split().str.len()
    clean_words = np.array([p.word_count for p in pres])
    own_mentions = sum(sum(1 for t in p.masked_types if t == y) for p, y in zip(pres, df["type"]))
    total_mentions = sum(len(p.masked_types) for p in pres)
    return {
        "source_file_md5": md5_before,
        "records_in_original_csv": n,
        "records_kept": n,
        "records_removed": 0,
        "step1_posts_seen": int(sum(p.raw_post_count for p in pres)),
        "step2_urls_removed": int(sum(p.url_count for p in pres)),
        "step2_records_with_urls": int(sum(p.url_count > 0 for p in pres)),
        "step3_mbti_mentions_masked": int(total_mentions),
        "step3_records_with_mentions": int(sum(len(p.masked_types) > 0 for p in pres)),
        "step3_mentions_of_own_type": int(own_mentions),
        "step5_empty_posts_dropped": int(sum(p.dropped_empty_posts for p in pres)),
        "posts_kept_total": int(sum(len(p.posts) for p in pres)),
        "records_with_zero_clean_words": int((clean_words == 0).sum()),
        "records_under_50_clean_words": int((clean_words < 50).sum()),
        "records_under_200_clean_words": int((clean_words < 200).sum()),
        "mean_words_raw_whitespace_split": round(float(raw_words.mean()), 1),
        "mean_words_after_cleaning": round(float(clean_words.mean()), 1),
        "min_words_after_cleaning": int(clean_words.min()),
        "max_words_after_cleaning": int(clean_words.max()),
    }


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/mbti_1.csv")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--cv-folds", type=int, default=5)
    args = ap.parse_args()

    root = Path(__file__).resolve().parent
    models_dir, reports_dir = root / "models", root / "reports"
    cm_dir = reports_dir / "confusion_matrices"
    for d in (models_dir, reports_dir, cm_dir):
        d.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(reports_dir / "train_log.txt", mode="w")])
    t0 = time.time()

    # 1. load original data (read-only) ------------------------------------
    data_path = Path(args.data).resolve()
    md5_before = md5_of(data_path)
    df = pd.read_csv(data_path)
    assert list(df.columns) == ["type", "posts"], df.columns
    assert df["type"].isin(MBTI_TYPES).all() and df[["type", "posts"]].notna().all().all()
    log.info("Loaded %s: %d rows, MD5 %s", data_path.name, len(df), md5_before)

    # 2. preprocess + features ---------------------------------------------
    pres = [preprocess_text(t) for t in df["posts"]]
    X_all = pd.DataFrame([extract_features(p) for p in pres], columns=FEATURE_NAMES)
    y_all = df["type"].to_numpy()
    assert len(X_all) == len(df) and not X_all.isna().any().any()
    plog = preprocessing_log(df, pres, md5_before)
    (reports_dir / "preprocessing_log.json").write_text(json.dumps(plog, indent=2))
    for k, v in plog.items():
        log.info("preprocessing | %s = %s", k, v)
    feat_table = X_all.copy()
    feat_table.insert(0, "type", y_all)  # label stored for reference only; never used as input
    feat_table.to_csv(reports_dir / "features_full.csv", index_label="row_index")
    log.info("Feature table: %d rows x %d features (saved to reports/features_full.csv)",
             *X_all.shape)

    # 3. one stratified split shared by every model -------------------------
    idx = np.arange(len(df))
    train_idx, test_idx = train_test_split(idx, test_size=args.test_size, random_state=args.seed,
                                           stratify=y_all)
    (reports_dir / "split_indices.json").write_text(json.dumps(
        {"seed": args.seed, "test_size": args.test_size,
         "train_idx": train_idx.tolist(), "test_idx": test_idx.tolist()}))
    y_train, y_test = y_all[train_idx], y_all[test_idx]
    classes = sorted(set(y_all))
    log.info("Split: train=%d test=%d (stratified, seed=%d)", len(train_idx), len(test_idx), args.seed)

    # 4/5. train + cross-validate on TRAIN only -----------------------------
    cv = StratifiedKFold(n_splits=args.cv_folds, shuffle=True, random_state=args.seed)
    fitted, cv_rows = {}, []
    for fs in ("A", "B"):
        cols = FEATURE_SETS[fs]
        X_train = X_all.iloc[train_idx][cols]
        for kind in ("logreg", "rf"):
            key = f"{kind}_{fs}"
            pipe = build_model(kind, args.seed)
            cvres = cross_validate(pipe, X_train, y_train, cv=cv, n_jobs=1,
                                   scoring={"accuracy": "accuracy", "macro_f1": "f1_macro"})
            row = {"model_key": key, "model": MODEL_LABELS[kind], "feature_set": fs,
                   "cv_accuracy_mean": cvres["test_accuracy"].mean(),
                   "cv_accuracy_std": cvres["test_accuracy"].std(),
                   "cv_macro_f1_mean": cvres["test_macro_f1"].mean(),
                   "cv_macro_f1_std": cvres["test_macro_f1"].std()}
            cv_rows.append(row)
            pipe.fit(X_train, y_train)
            fitted[key] = pipe
            log.info("%-10s CV(train only): acc=%.4f±%.4f macroF1=%.4f±%.4f", key,
                     row["cv_accuracy_mean"], row["cv_accuracy_std"],
                     row["cv_macro_f1_mean"], row["cv_macro_f1_std"])
    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(reports_dir / "cv_results.csv", index=False)

    # default model = best CV macro-F1 on the training set (no test data involved)
    best = cv_df.sort_values("cv_macro_f1_mean", ascending=False).iloc[0]
    default_key = best["model_key"]
    log.info("Default model for predict.py (best CV macro-F1 on train): %s", default_key)

    # save models + metadata (before any test/slice evaluation) --------------
    for key, pipe in fitted.items():
        joblib.dump(pipe, models_dir / f"{key}.joblib", compress=3)
    model_info = {
        "default_model_key": default_key,
        "default_selection_rule": "highest 5-fold CV macro-F1 on the training set only",
        "models": {k: {"model": MODEL_LABELS[k.split('_')[0]], "feature_set": k.split('_')[1],
                       "features": FEATURE_SETS[k.split('_')[1]]} for k in fitted},
        "classes": classes,
        "seed": args.seed, "test_size": args.test_size,
        "sklearn_version": sklearn.__version__,
        "dataset_md5": md5_before,
    }
    (models_dir / "model_info.json").write_text(json.dumps(model_info, indent=2))

    # 6. evaluation ----------------------------------------------------------
    raw_test = df["posts"].iloc[test_idx].tolist()
    eval_sets = {
        "test_full": X_all.iloc[test_idx].reset_index(drop=True),
        "test_slice200": pd.DataFrame(
            [text_to_features(t, max_words=200) for t in raw_test], columns=FEATURE_NAMES),
        "test_slice200_single_block": pd.DataFrame(
            [text_to_features(t, max_words=200, single_block=True) for t in raw_test],
            columns=FEATURE_NAMES),
    }
    slice_words = eval_sets["test_slice200"]["word_count"]
    log.info("200-word slices: %d test records, mean words=%.1f, records with <200 words=%d "
             "(they keep all the words they have)", len(slice_words), slice_words.mean(),
             int((slice_words < 200).sum()))

    summary_rows, per_class_rows = [], []
    for set_name, X_eval in eval_sets.items():
        # majority-class baseline (context for the numbers)
        dummy = DummyClassifier(strategy="most_frequent").fit(X_all.iloc[train_idx][FEATURE_NAMES], y_train)
        pred = dummy.predict(X_eval[FEATURE_NAMES])
        summary_rows.append({"eval_set": set_name, "model_key": "baseline_majority",
                             "model": "Majority-class baseline", "feature_set": "-",
                             **metrics_row(y_test, pred)})
        for key, pipe in fitted.items():
            fs = key.split("_")[1]
            pred = pipe.predict(X_eval[FEATURE_SETS[fs]])
            summary_rows.append({"eval_set": set_name, "model_key": key,
                                 "model": MODEL_LABELS[key.split("_")[0]], "feature_set": fs,
                                 **metrics_row(y_test, pred)})
            rep = classification_report(y_test, pred, labels=classes, output_dict=True, zero_division=0)
            for c in classes:
                per_class_rows.append({"eval_set": set_name, "model_key": key, "class": c,
                                       "precision": rep[c]["precision"], "recall": rep[c]["recall"],
                                       "f1": rep[c]["f1-score"], "support": int(rep[c]["support"])})
            cm = confusion_matrix(y_test, pred, labels=classes)
            pd.DataFrame(cm, index=classes, columns=classes).to_csv(cm_dir / f"{key}__{set_name}.csv")
            save_confusion_png(cm, classes, f"{MODEL_LABELS[key.split('_')[0]]} (feature set {fs}) - {set_name}",
                               cm_dir / f"{key}__{set_name}.png")
            (reports_dir / "classification_reports").mkdir(exist_ok=True)
            (reports_dir / "classification_reports" / f"{key}__{set_name}.txt").write_text(
                classification_report(y_test, pred, labels=classes, zero_division=0, digits=3))

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(reports_dir / "results_summary.csv", index=False)
    pd.DataFrame(per_class_rows).to_csv(reports_dir / "per_class_metrics.csv", index=False)

    # human-readable summary -------------------------------------------------
    lines = ["# Evaluation results (measured by ml/train.py)\n",
             f"Train records: {len(train_idx)}, test records: {len(test_idx)}, seed {args.seed}.\n",
             "## Cross-validation on the training set only (5-fold)\n",
             "| Model | Feature set | CV accuracy | CV macro F1 |", "|---|---|---|---|"]
    for r in cv_rows:
        lines.append(f"| {r['model']} | {r['feature_set']} | {r['cv_accuracy_mean']:.3f} ± {r['cv_accuracy_std']:.3f} "
                     f"| {r['cv_macro_f1_mean']:.3f} ± {r['cv_macro_f1_std']:.3f} |")
    for set_name in eval_sets:
        lines += ["", f"## Held-out evaluation: {set_name}\n",
                  "| Model | Feature set | Accuracy | Macro F1 | Macro precision | Macro recall |",
                  "|---|---|---|---|---|---|"]
        for _, r in summary[summary.eval_set == set_name].iterrows():
            lines.append(f"| {r['model']} | {r['feature_set']} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} "
                         f"| {r['macro_precision']:.3f} | {r['macro_recall']:.3f} |")
    (reports_dir / "results_summary.md").write_text("\n".join(lines) + "\n")
    log.info("\n%s", "\n".join(lines))

    # 7. confirm the original file is untouched ------------------------------
    md5_after = md5_of(data_path)
    assert md5_after == md5_before, "ORIGINAL CSV CHANGED!"
    log.info("Original CSV unchanged (MD5 before == after == %s). Done in %.0fs.", md5_after, time.time() - t0)


if __name__ == "__main__":
    main()
