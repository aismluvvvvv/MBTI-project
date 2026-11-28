"""
preprocessing.py
================
Text cleaning for the PersonalityAI ML component.

This ONE module is used by BOTH training and prediction, so the text is
always cleaned in exactly the same way.  The original Kaggle CSV is never
modified: everything here works on strings held in memory.

Steps (in this order) for every text:
    1. Strip the outer quote characters and split the text into posts on '|||'.
       (A text typed by a user has no '|||', so it becomes ONE post.)
    2. For each post separately:
         a. count the URLs in it (raw URL count is kept as a feature),
         b. remove the URLs,
         c. mask explicit MBTI type mentions (INTJ, infp, ENFPs, INFJ's ...),
         d. collapse repeated whitespace and close the gap left before , . ! ?
    3. Drop posts that are empty after cleaning (for example link-only posts).
    4. Optionally keep only the first `max_words` cleaned words
       (used ONLY to build the 200-word EVALUATION set).
    5. Optionally merge all posts into one block (used ONLY to simulate the
       way the Streamlit app will send a single typed text).
"""

import re
from dataclasses import dataclass, field
from typing import List

MBTI_TYPES = [
    "INTJ", "INTP", "ENTJ", "ENTP", "INFJ", "INFP", "ENFJ", "ENFP",
    "ISTJ", "ISFJ", "ESTJ", "ESFJ", "ISTP", "ISFP", "ESTP", "ESFP",
]

POST_SEPARATOR = "|||"

# URL = http(s)://... or www.... up to the next whitespace.
# It is applied to ONE post at a time, so it can never swallow the '|||'
# separator or the text of the next post.
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)

# MBTI mention = one of the 16 exact codes (any capitalisation) with an
# optional plural 's or possessive 's / ’s, NOT glued to other letters/digits.
# Because only the 16 exact codes can match, ordinary words are never changed.
MBTI_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])(?:" + "|".join(MBTI_TYPES) + r")(?:s|'s|\u2019s)?(?![A-Za-z0-9])",
    re.IGNORECASE,
)

_WHITESPACE = re.compile(r"\s+")
# After removing a URL / type name, a space can be left before , . ! ?  ("an , see").
# Closing that gap stops the punctuation mark from being counted as a separate word.
# (Only , . ! ? are touched, so emoticons such as ":)" or ";)" stay intact.)
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.!?])")


@dataclass
class PreprocessResult:
    """Everything the feature extractor needs about one text."""
    posts: List[str]                 # cleaned, non-empty posts (possibly truncated)
    url_count: int = 0               # URLs found in the (included) raw posts
    masked_types: List[str] = field(default_factory=list)  # e.g. ['INFP', 'INTJ']
    raw_post_count: int = 0          # posts seen before dropping empty ones
    dropped_empty_posts: int = 0     # posts that were empty after cleaning

    @property
    def text(self) -> str:
        return " ".join(self.posts)

    @property
    def word_count(self) -> int:
        return len(self.text.split())


def clean_post(post: str):
    """Clean ONE post. Returns (cleaned_text, url_count, masked_types)."""
    url_count = len(URL_PATTERN.findall(post))
    post = URL_PATTERN.sub(" ", post)
    masked = [m.group(0)[:4].upper() for m in MBTI_PATTERN.finditer(post)]
    post = MBTI_PATTERN.sub(" ", post)
    post = _WHITESPACE.sub(" ", post).strip()
    post = _SPACE_BEFORE_PUNCT.sub(r"\1", post)
    return post, url_count, masked


def preprocess_text(raw: str, max_words: int = None, single_block: bool = False) -> PreprocessResult:
    """
    Clean a raw text (a Kaggle record or a user-written text).

    max_words    : keep only the first `max_words` cleaned words.  Posts are
                   taken in order; the last post is cut if needed.  URLs are
                   counted only in the posts that were actually processed.
    single_block : merge all kept posts into ONE post (simulates app input).
    """
    if raw is None:
        raw = ""
    raw = raw.strip()
    # The Kaggle file wraps each record in one pair of quote characters.
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ("'", '"'):
        raw = raw[1:-1]

    result = PreprocessResult(posts=[])
    words_so_far = 0

    for post in raw.split(POST_SEPARATOR):
        if max_words is not None and words_so_far >= max_words:
            break  # budget used up: later posts are not processed at all
        result.raw_post_count += 1
        cleaned, urls, masked = clean_post(post)
        result.url_count += urls
        result.masked_types.extend(masked)
        if not cleaned:
            result.dropped_empty_posts += 1
            continue
        if max_words is not None:
            words = cleaned.split()
            room = max_words - words_so_far
            if len(words) > room:
                cleaned = " ".join(words[:room])
        result.posts.append(cleaned)
        words_so_far += len(cleaned.split())

    if single_block and result.posts:
        result.posts = [" ".join(result.posts)]
    return result
