"""Look inside the model: which wording it leans on and which labels it mixes up."""
import numpy as np

from .read import LABELS


def top_terms(bundle, n=8):
    names = bundle["vectorizer"].get_feature_names_out()
    return {str(c): [str(names[i]) for i in np.argsort(-w)[:n]]
            for c, w in zip(bundle["model"].classes_, bundle["model"].coef_)}


def confusions(matrix, n=5):
    m = np.array(matrix)
    pairs = [(LABELS[i], LABELS[j], int(m[i, j])) for i in range(len(m)) for j in range(len(m)) if i != j]
    return [{"actual": a, "predicted": b, "count": c} for a, b, c in sorted(pairs, key=lambda p: -p[2])[:n]]


def term_effects(bundle, text, label, n=8):
    """Terms in this claim that push most towards or away from `label`."""
    x = bundle["vectorizer"].transform([text]).tocoo()
    names = bundle["vectorizer"].get_feature_names_out()
    w = bundle["model"].coef_[list(bundle["model"].classes_).index(label)]
    rows = [{"term": str(names[j]), "push": float(v * w[j])} for j, v in zip(x.col, x.data)]
    return sorted(rows, key=lambda r: -abs(r["push"]))[:n]
