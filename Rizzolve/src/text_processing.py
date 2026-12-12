import re
from typing import Any


def clean_text(text: Any) -> str:
    """
    Normalize customer-support messages consistently for training and inference.

    - Handles None / missing / non-string input safely.
    - Lowercases text.
    - Removes URLs and HTML tags.
    - Preserves letters, numbers, whitespace, and apostrophes (for contractions/negation).
    - Collapses repeated whitespace.
    """
    if text is None:
        return ""

    text_str = str(text)
    if text_str.lower() == "nan":
        return ""

    text_str = text_str.lower()
    text_str = re.sub(r"<.*?>", " ", text_str)
    text_str = re.sub(r"http\S+|www\.\S+", " ", text_str)
    text_str = re.sub(r"[^a-z0-9\s']", " ", text_str)
    text_str = re.sub(r"\s+", " ", text_str)

    return text_str.strip()
