"""
Simple tests (no pytest needed).  Run from the project root:

    python -m ml.tests.test_pipeline
"""

from ml.preprocessing import preprocess_text
from ml.feature_extraction import FEATURE_NAMES, FEATURE_SETS, LENGTH_ONLY_FEATURES, text_to_features


def test_url_removed_per_post_and_separator_kept():
    raw = "'hello world http://a.com/x|||http://b.com/y|||second post here www.c.org ok'"
    pre = preprocess_text(raw)
    assert pre.url_count == 3, pre.url_count
    assert pre.posts == ["hello world", "second post here ok"], pre.posts
    assert pre.dropped_empty_posts == 1


def test_masking_only_exact_type_codes():
    raw = "I am an INFP, my friends are ENTPs and infj's. Instep, intjection, INFPx, XINTJ stay."
    pre = preprocess_text(raw)
    assert pre.masked_types == ["INFP", "ENTP", "INFJ"], pre.masked_types
    for kept in ("Instep", "intjection", "INFPx", "XINTJ"):
        assert kept in pre.text, kept
    assert "INFP," not in pre.text and "ENTPs" not in pre.text


def test_no_stray_punctuation_word_after_masking():
    pre = preprocess_text("I am an INFP, see http://x.com/a. Right ENTP! ok :) ;)")
    # (a '.' glued to the end of a URL is part of the URL match and is removed with it)
    assert pre.text == "I am an, see Right! ok :) ;)", pre.text
    assert pre.word_count == 8


def test_max_words_slice():
    raw = "|||".join(["one two three four five"] * 100)
    pre = preprocess_text(raw, max_words=12)
    assert pre.word_count == 12
    assert len(pre.posts) == 3          # 5 + 5 + 2 words
    assert pre.posts[-1] == "one two"


def test_single_block():
    pre = preprocess_text("a b c|||d e f", single_block=True)
    assert pre.posts == ["a b c d e f"]


def test_feature_names_and_sets():
    feats = text_to_features("I think you are right. Why not? We could try it!!! (maybe) :)")
    assert list(feats) == FEATURE_NAMES and len(FEATURE_NAMES) == 26
    assert len(FEATURE_SETS["A"]) == 26 and len(FEATURE_SETS["B"]) == 22
    assert not set(LENGTH_ONLY_FEATURES) & set(FEATURE_SETS["B"])
    assert "type" not in FEATURE_NAMES and "label" not in FEATURE_NAMES


def test_feature_values_simple_text():
    f = text_to_features("I love my dog. Do you love yours? We don't know!")
    assert f["word_count"] == 11 and f["sentence_count"] == 3 and f["post_count"] == 1
    assert f["question_marks"] > 0 and f["exclamation_marks"] > 0
    assert f["first_person"] > 0 and f["second_person"] > 0 and f["we_pronouns"] > 0
    assert f["negation_rate"] > 0 and f["url_count"] == 0


def test_empty_text_is_safe():
    f = text_to_features("")
    assert f["word_count"] == 0 and f["avg_word_length"] == 0.0


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"{len(tests)} tests passed")
