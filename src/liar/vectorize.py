"""Two ways to turn a claim into numbers. Both learn their vocabulary from training text only."""
from sklearn.feature_extraction.text import TfidfVectorizer


def make(kind):
    if kind == "words":
        # the token pattern keeps one-letter words and numbers; no stop list, so "not" survives
        return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")
    if kind == "characters":
        return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)
    raise ValueError(kind)
