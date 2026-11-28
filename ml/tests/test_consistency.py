"""
Checks that training and prediction use the same preprocessing/features.
Needs the trained models and the original CSV.  Run from the project root:

    python -m ml.tests.test_consistency
"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from ml.feature_extraction import FEATURE_NAMES, FEATURE_SETS, text_to_features
from ml.predict import available_models, predict_mbti

ROOT = Path(__file__).resolve().parents[1]
DATA = Path("data/mbti_1.csv")
df = pd.read_csv(DATA)
feat_table = pd.read_csv(ROOT / "reports" / "features_full.csv", index_col="row_index")
split = json.loads((ROOT / "reports" / "split_indices.json").read_text())


def test_training_table_equals_pipeline_function():
    """Rows saved during training == text_to_features() on the same raw text."""
    for i in [0, 1, 500, 3559, 5000, 8674]:
        fresh = text_to_features(df.loc[i, "posts"])
        saved = feat_table.loc[i, FEATURE_NAMES]
        assert np.allclose([fresh[n] for n in FEATURE_NAMES], saved.to_numpy(dtype=float),
                           rtol=1e-9, atol=1e-9), i


def test_label_not_in_features():
    assert "type" not in FEATURE_NAMES
    assert list(feat_table.columns[1:]) == FEATURE_NAMES  # column 0 is the label, kept apart


def test_split_is_disjoint_and_complete():
    tr, te = set(split["train_idx"]), set(split["test_idx"])
    assert not tr & te and len(tr) + len(te) == len(df) == 8675


def test_200_word_slice_is_taken_from_test_records_only():
    for i in split["test_idx"][:25]:
        f = text_to_features(df.loc[i, "posts"], max_words=200)
        assert f["word_count"] <= 200


def test_predict_output_structure_and_determinism():
    text = ("I enjoy spending quiet evenings reading and thinking about the future. "
            "Sometimes I worry that I am too careful, but I like planning things in advance. ") * 5
    for key in available_models():
        a, b = predict_mbti(text, key), predict_mbti(text, key)
        assert a == b
        assert set(["predicted_type", "confidence", "model"]) <= set(a)
        assert math.isclose(sum(a["probabilities"].values()), 1.0, abs_tol=1e-3)
        assert a["predicted_type"] == next(iter(a["probabilities"]))
        assert a["confidence"] == a["probabilities"][a["predicted_type"]]


def test_model_c_training_features_equal_pipeline_function():
    """Model C rows saved in training == text_to_features(first 200 words, one block)."""
    from ml.feature_extraction import FEATURE_SETS as FS
    table = pd.read_csv(ROOT / "reports" / "model_c" / "features_slice200_single_block.csv", index_col="row_index")
    for i in [0, 3559, 7814]:
        fresh = text_to_features(df.loc[i, "posts"], max_words=200, single_block=True)
        assert np.allclose([fresh[n] for n in FEATURE_NAMES], table.loc[i, FEATURE_NAMES].to_numpy(dtype=float))
    assert len(FS["C"]) == 20
    for banned in ["post_count", "avg_words_per_post", "url_per_post", "word_count", "sentence_count", "char_count"]:
        assert banned not in FS["C"]


def test_model_c_prediction_uses_first_200_words_only_and_default_unchanged():
    from ml.predict import _model_info
    assert _model_info()["default_model_key"] == "rf_A"
    base = "I like long walks and quiet books. " * 30        # 210 words
    longer = base + "Completely different extra words here! " * 40
    a, b = predict_mbti(base, "rf_C"), predict_mbti(longer, "rf_C")
    assert a["word_count"] == b["word_count"] == 200
    assert a["predicted_type"] == b["predicted_type"] and a["probabilities"] == b["probabilities"]
    assert a["feature_set"] == "C" and "This model uses only the first 200 words of the text." in b["warnings"]
    short = predict_mbti("I like long walks and quiet books. " * 10, "rf_C")
    assert any("trained on 200-word texts" in w for w in short["warnings"])


def test_predict_ignores_type_names_and_urls():
    base = "I like long walks and quiet books. " * 20   # 140 words, no short-text warning
    noisy = base + " I am an INFP, see http://example.com/infp ENTPs"
    a, b = predict_mbti(base), predict_mbti(noisy)
    assert not a["warnings"] and b["word_count"] == a["word_count"] + 4  # kept: I am an see; removed: INFP, URL, ENTPs
    assert "MBTI type names in the text were ignored on purpose." in b["warnings"]


def test_empty_text_raises():
    for bad in ["", "   ", "http://only-a-link.com"]:
        try:
            predict_mbti(bad)
        except ValueError:
            continue
        raise AssertionError(f"no ValueError for {bad!r}")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"{len(tests)} tests passed")
