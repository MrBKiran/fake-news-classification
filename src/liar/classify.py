"""Tune linear models on validation, set an abstention rule, and predict."""
import argparse
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.svm import LinearSVC

from . import audit, read, vectorize
from .read import LABELS

SEED = 42
KEEP = 0.5  # the abstention rule answers the most clear-cut half of validation claims


def estimator(name, C):
    if name == "logistic":
        return LogisticRegression(C=C, class_weight="balanced", max_iter=2000)
    return LinearSVC(C=C, class_weight="balanced", random_state=SEED)


def metrics(y, pred):
    return {"macro_f1": f1_score(y, pred, labels=LABELS, average="macro", zero_division=0),
            "balanced_accuracy": balanced_accuracy_score(y, pred), "accuracy": accuracy_score(y, pred)}


def fit(train, valid):
    """Try every combination and keep the best validation macro-F1."""
    results, best = [], None
    for kind in ("words", "characters"):
        vec = vectorize.make(kind)
        A, B = vec.fit_transform(train["statement"]), vec.transform(valid["statement"])
        for name, grid in {"logistic": (0.1, 0.3, 1, 3), "svm": (0.01, 0.03, 0.1, 0.3)}.items():
            for C in grid:
                clf = estimator(name, C).fit(A, train["label"])
                row = {"text": kind, "model": name, "C": C, **metrics(valid["label"], clf.predict(B))}
                results.append(row)
                if best is None or row["macro_f1"] > best[0]["macro_f1"]:
                    best = (row, vec, clf)
    config, vec, clf = best
    margin = margins(clf, vec.transform(valid["statement"]))[2]
    return {"vectorizer": vec, "model": clf, "config": config,
            "min_margin": float(np.quantile(margin, 1 - KEEP))}, results


def margins(clf, X):
    """Best class, runner-up and the gap between their decision scores (not a probability)."""
    s = clf.decision_function(X)
    order = np.argsort(-s, axis=1)
    rows = np.arange(len(s))
    return clf.classes_[order[:, 0]], clf.classes_[order[:, 1]], s[rows, order[:, 0]] - s[rows, order[:, 1]]


def predict(bundle, texts):
    """One dict per claim. Only the text is used."""
    X = bundle["vectorizer"].transform([read.normalize(t) for t in texts])
    best, second, gap = margins(bundle["model"], X)
    out = []
    for i in range(X.shape[0]):
        if X[i].nnz == 0:
            out.append({"status": "insufficient text", "label": None, "runner_up": None, "margin": None})
        else:
            status = "answered" if gap[i] >= bundle["min_margin"] else "too close to call"
            out.append({"status": status, "label": str(best[i]), "runner_up": str(second[i]), "margin": float(gap[i])})
    return out


def evaluate(bundle, table):
    X, y = bundle["vectorizer"].transform(table["statement"]), table["label"].to_numpy()
    pred, _, gap = margins(bundle["model"], X)
    accept = gap >= bundle["min_margin"]
    recalls = recall_score(y, pred, labels=LABELS, average=None, zero_division=0)
    return {"rows": len(y), **metrics(y, pred), "recall": dict(zip(LABELS, recalls.tolist())),
            "confusion": confusion_matrix(y, pred, labels=LABELS).tolist(),
            "abstention": {"coverage": float(accept.mean()),
                           "accuracy_when_answering": float((pred == y)[accept].mean()) if accept.any() else None}}


def speaker_split(pool):
    """70/15/15 with no speaker in two parts."""
    a, rest = next(GroupShuffleSplit(1, test_size=0.30, random_state=SEED).split(pool, groups=pool["speaker"]))
    rest = pool.iloc[rest]
    b, c = next(GroupShuffleSplit(1, test_size=0.50, random_state=SEED).split(rest, groups=rest["speaker"]))
    return pool.iloc[a], rest.iloc[b], rest.iloc[c]


def run(tables, missing, artifacts=None, report=None):
    bundle, tried = fit(tables["train"], tables["valid"])
    majority = tables["train"]["label"].mode()[0]
    test_y = tables["test"]["label"]
    tr, va, te = speaker_split(pd.concat([tables["train"], tables["valid"]], ignore_index=True))
    unseen, _ = fit(tr, va)
    out = {"rows": {s: len(t) for s, t in tables.items()}, "missing_statements": missing,
           "repeated_across_splits": read.collisions(tables), "seed": SEED,
           "majority_baseline": {"label": majority, **metrics(test_y, [majority] * len(test_y))},
           "validation_runs": tried, "chosen": bundle["config"], "min_margin": bundle["min_margin"],
           "official_test": evaluate(bundle, tables["test"]),
           "unseen_speakers": {"chosen": unseen["config"], **evaluate(unseen, te)},
           "top_terms": audit.top_terms(bundle), "device": f"CPU, Python {platform.python_version()}"}
    out["common_confusions"] = audit.confusions(out["official_test"]["confusion"])
    if artifacts:
        Path(artifacts).mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, Path(artifacts) / "model.joblib")
    if report:
        Path(report).parent.mkdir(parents=True, exist_ok=True)
        Path(report).write_text(json.dumps(out, indent=2))
    return bundle, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/raw/liar_dataset.zip")
    a = ap.parse_args()
    if not Path(a.data).exists():
        raise SystemExit(f"{a.data} not found. Download it first (see README, 'Data').")
    _, r = run(*read.load(a.data), "artifacts", "reports/metrics.json")
    print(json.dumps({k: v for k, v in r.items() if k != "validation_runs"}, indent=1))
    for v in r["validation_runs"]:
        print(v["text"], v["model"], v["C"], round(v["macro_f1"], 3))
