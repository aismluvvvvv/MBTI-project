"""
feature_extraction.py
=====================
Turns a cleaned text into a fixed list of 26 numerical writing-style features.

The same function is used in training and in prediction (see predict.py), so
a text always produces the same numbers.  The MBTI label is never used here.

Rate features are "per 100 words" so that long and short texts are comparable.
"""

import re
from typing import Dict, List

from .preprocessing import PreprocessResult, preprocess_text

# --------------------------------------------------------------------------
# Feature names (the ORDER here is the column order used by the models)
# --------------------------------------------------------------------------
LENGTH_ONLY_FEATURES = ["word_count", "char_count", "post_count", "sentence_count"]

FEATURE_NAMES: List[str] = [
    # Length and structure
    "word_count", "char_count", "sentence_count", "post_count",
    "avg_word_length", "avg_sentence_length", "avg_words_per_post",
    "type_token_ratio",
    # Punctuation (per 100 words)
    "question_marks", "exclamation_marks", "commas", "ellipses", "quotes", "parentheses",
    # Pronouns (per 100 words)
    "first_person", "second_person", "third_person", "we_pronouns",
    # Style signals
    "uppercase_word_ratio", "capitalized_ratio", "digit_ratio",
    "emoticon_rate", "hedging_rate", "negation_rate",
    "url_count", "url_per_post",
]

FEATURES_WITHOUT_LENGTH: List[str] = [f for f in FEATURE_NAMES if f not in LENGTH_ONLY_FEATURES]

# Model C (trained on the first 200 cleaned words of every record, one continuous block).
# Dropped: the 3 features that depend on the original multi-post structure
# (post_count, avg_words_per_post, url_per_post) and the 3 remaining length-related ones
# that carry no style information in a fixed 200-word window (word_count is constant,
# sentence_count = 200 / avg_sentence_length, char_count shifts with text length).
MODEL_C_EXCLUDED = ["post_count", "avg_words_per_post", "url_per_post",
                    "word_count", "sentence_count", "char_count"]
FEATURES_MODEL_C: List[str] = [f for f in FEATURE_NAMES if f not in MODEL_C_EXCLUDED]

FEATURE_SETS = {
    "A": FEATURE_NAMES,            # Model A: all 26 features
    "B": FEATURES_WITHOUT_LENGTH,  # Model B: without the 4 length-only features
    "C": FEATURES_MODEL_C,         # Model C: 20 features, 200-word single-block texts
}

# --------------------------------------------------------------------------
# Word lists (lower case, apostrophes normalised to ')
# --------------------------------------------------------------------------
FIRST_PERSON = {"i", "me", "my", "mine", "myself", "i'm", "im", "i've", "ive", "i'd", "i'll"}
SECOND_PERSON = {"you", "your", "yours", "yourself", "yourselves",
                 "you're", "youre", "you've", "you'd", "you'll"}
THIRD_PERSON = {"he", "she", "they", "him", "her", "hers", "them", "his", "their", "theirs",
                "himself", "herself", "themselves",
                "he's", "she's", "they're", "they've", "they'd", "they'll", "he'd", "she'd"}
WE_PRONOUNS = {"we", "us", "our", "ours", "ourselves", "we're", "we've", "we'd", "we'll"}

HEDGING_WORDS = {"maybe", "perhaps", "probably", "possibly", "somewhat", "apparently",
                 "seems", "seem", "seemed", "might", "guess", "suppose", "likely"}
HEDGING_PHRASES = re.compile(r"\b(?:i think|kind of|sort of|i guess|i feel like|not sure|i suppose)\b")

NEGATION_WORDS = {"not", "no", "never", "nothing", "nobody", "none", "neither", "nor",
                  "nowhere", "cannot", "without"}

# --------------------------------------------------------------------------
# Regular expressions
# --------------------------------------------------------------------------
TOKEN = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")           # words incl. don't, I'm
LETTER_TOKEN = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\u2026\s*")
ELLIPSIS = re.compile(r"\.{2,}|\u2026")
EMOTICON = re.compile(r"(?<!\w)(?:[:;=]'?-?[)(DPpOo/\\|3])(?!\w)|<3|\^_\^|(?<!\w)xD(?!\w)")


def _per_100(count: float, words: int) -> float:
    return 100.0 * count / max(1, words)


def extract_features(pre: PreprocessResult) -> Dict[str, float]:
    """Compute the 26 features from an already preprocessed text."""
    text = pre.text
    posts = pre.posts
    words = text.split()
    n_words = len(words)
    n_chars = len(text)
    n_posts = len(posts)

    # normalise typographic apostrophes so that I’m == I'm
    lowered = text.lower().replace("\u2019", "'")
    tokens = TOKEN.findall(lowered)
    letter_tokens = LETTER_TOKEN.findall(text.replace("\u2019", "'"))

    # sentences (counted inside each post)
    n_sentences = 0
    for post in posts:
        n_sentences += len([s for s in SENTENCE_SPLIT.split(post) if s.strip()])

    # word-list counts
    first = sum(t in FIRST_PERSON for t in tokens)
    second = sum(t in SECOND_PERSON for t in tokens)
    third = sum(t in THIRD_PERSON for t in tokens)
    we = sum(t in WE_PRONOUNS for t in tokens)
    hedging = sum(t in HEDGING_WORDS for t in tokens) + len(HEDGING_PHRASES.findall(lowered))
    negation = sum((t in NEGATION_WORDS) or t.endswith("n't") for t in tokens)

    # capitalisation / digits
    caps_words = sum(1 for t in letter_tokens if len(t) >= 2 and t.isupper())
    capitalized = sum(1 for t in letter_tokens if t[0].isupper())
    digits = sum(ch.isdigit() for ch in text)

    # vocabulary richness on the first 200 tokens
    first200 = tokens[:200]
    ttr = len(set(first200)) / len(first200) if first200 else 0.0

    feats = {
        "word_count": float(n_words),
        "char_count": float(n_chars),
        "sentence_count": float(n_sentences),
        "post_count": float(n_posts),
        "avg_word_length": (sum(len(t) for t in letter_tokens) / len(letter_tokens)) if letter_tokens else 0.0,
        "avg_sentence_length": n_words / max(1, n_sentences),
        "avg_words_per_post": n_words / max(1, n_posts),
        "type_token_ratio": ttr,
        "question_marks": _per_100(text.count("?"), n_words),
        "exclamation_marks": _per_100(text.count("!"), n_words),
        "commas": _per_100(text.count(","), n_words),
        "ellipses": _per_100(len(ELLIPSIS.findall(text)), n_words),
        "quotes": _per_100(text.count('"') + text.count("\u201c") + text.count("\u201d"), n_words),
        "parentheses": _per_100(text.count("(") + text.count(")"), n_words),
        "first_person": _per_100(first, n_words),
        "second_person": _per_100(second, n_words),
        "third_person": _per_100(third, n_words),
        "we_pronouns": _per_100(we, n_words),
        "uppercase_word_ratio": caps_words / max(1, len(letter_tokens)),
        "capitalized_ratio": capitalized / max(1, len(letter_tokens)),
        "digit_ratio": digits / max(1, n_chars),
        "emoticon_rate": _per_100(len(EMOTICON.findall(text)), n_words),
        "hedging_rate": _per_100(hedging, n_words),
        "negation_rate": _per_100(negation, n_words),
        "url_count": float(pre.url_count),
        "url_per_post": pre.url_count / max(1, n_posts),
    }
    assert list(feats) == FEATURE_NAMES  # guards against accidental reordering
    return feats


def text_to_features(raw_text: str, max_words: int = None, single_block: bool = False) -> Dict[str, float]:
    """Raw text -> preprocess -> 26 features.  The single entry point used everywhere."""
    return extract_features(preprocess_text(raw_text, max_words=max_words, single_block=single_block))
