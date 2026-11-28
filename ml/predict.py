"""
predict.py
==========
Prediction interface for the Streamlit app.

    from ml.predict import predict_mbti
    result = predict_mbti("I like to plan my week ...")
    # {"predicted_type": "...", "confidence": 0.xx, "model": "Random Forest", ...}

The text goes through exactly the same code as in training
(preprocess_text -> extract_features), then through the saved model.
The user's text is always handled as ONE block of text (single_block=True),
the same way as in the 'test_slice200_single_block' evaluation.

IMPORTANT: this is a self-reflection tool, not a psychological or medical
diagnosis.  The measured accuracy of these models is low (see README).
"""

import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional

import joblib
import pandas as pd

from .feature_extraction import FEATURE_SETS, text_to_features
from .preprocessing import preprocess_text

MODELS_DIR = Path(__file__).resolve().parent / "models"
SHORT_TEXT_WORDS = 100


@lru_cache(maxsize=1)
def _model_info() -> dict:
    return json.loads((MODELS_DIR / "model_info.json").read_text())


@lru_cache(maxsize=8)
def _load_model(model_key: str):
    return joblib.load(MODELS_DIR / f"{model_key}.joblib")


def available_models():
    """List of model keys, e.g. ['logreg_A', 'rf_A', 'logreg_B', 'rf_B']."""
    return list(_model_info()["models"])


def predict_mbti(text: str, model_key: Optional[str] = None) -> Dict:
    """
    Predict a possible MBTI type from a text.

    text      : the user's description of themselves (about 200+ words).
    model_key : optional, one of available_models().  Default = the model
                saved as default in models/model_info.json (unchanged: rf_A).

    Returns a dict:
        predicted_type : str   e.g. "INFP"
        confidence     : float model probability estimate of the predicted type (0..1).
                         NOT a guaranteed calibrated probability (see README, section 8).
        model          : str   "Random Forest" or "Logistic Regression"
        feature_set    : str   "A" (all 26 features), "B" (without length features) or
                         "C" (20 features, first 200 words as one block)
        probabilities  : dict  all 16 classes, sorted from most to least likely
        word_count     : int   words left after cleaning
        warnings       : list  human-readable notes (e.g. text is short)
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    info = _model_info()
    key = model_key or info["default_model_key"]
    if key not in info["models"]:
        raise ValueError(f"Unknown model_key {key!r}. Choose from {available_models()}")
    meta = info["models"][key]
    max_words = meta.get("max_words")   # 200 for the *_C models, None for A and B

    pre = preprocess_text(text, max_words=max_words, single_block=True)
    if pre.word_count == 0:
        raise ValueError("The text is empty after cleaning (only URLs / type names?). Please write more.")

    feats = text_to_features(text, max_words=max_words, single_block=True)          # same function as in training
    X = pd.DataFrame([feats])[FEATURE_SETS[meta["feature_set"]]]  # same column order as training
    pipe = _load_model(key)
    proba = pipe.predict_proba(X)[0]
    classes = list(pipe.classes_)
    order = sorted(range(len(classes)), key=lambda i: -proba[i])
    best = order[0]

    warnings = []
    if pre.word_count < SHORT_TEXT_WORDS:
        warnings.append(f"The text has only {pre.word_count} words; 200+ words are recommended.")
    if max_words is not None:
        full_words = preprocess_text(text, single_block=True).word_count
        if full_words > max_words:
            warnings.append(f"This model uses only the first {max_words} words of the text.")
        elif pre.word_count < max_words:
            warnings.append(f"This model was trained on {max_words}-word texts; shorter texts are less reliable.")
    if pre.masked_types:
        warnings.append("MBTI type names in the text were ignored on purpose.")

    return {
        "predicted_type": classes[best],
        "confidence": round(float(proba[best]), 4),
        "model": meta["model"],
        "feature_set": meta["feature_set"],
        "probabilities": {classes[i]: round(float(proba[i]), 4) for i in order},
        "word_count": pre.word_count,
        "warnings": warnings,
    }


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Predict an MBTI type from a text")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--text", help="the text to analyse")
    g.add_argument("--file", help="path of a .txt file with the text")
    ap.add_argument("--model", default=None, help=f"model key, default from model_info.json")
    a = ap.parse_args()
    content = a.text if a.text is not None else Path(a.file).read_text(encoding="utf-8")
    print(json.dumps(predict_mbti(content, a.model), indent=2))
