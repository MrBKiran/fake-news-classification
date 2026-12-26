"""Export the chosen linear model for the web page in docs/. Term weights only, no statements."""
import json
from pathlib import Path

import joblib

from .read import LABELS


def site_data(bundle, report):
    if bundle["config"]["text"] != "words":
        raise ValueError("The page only runs the word-based model")
    vec, clf = bundle["vectorizer"], bundle["model"]
    # coefficients in millionths, to keep the file small
    weights = (clf.coef_ * 1e6).round().astype(int).T.tolist()
    return {"classes": clf.classes_.tolist(), "labels": LABELS, "intercept": clf.intercept_.tolist(),
            "min_margin": bundle["min_margin"], "terms": vec.get_feature_names_out().tolist(),
            "idf": vec.idf_.round(6).tolist(), "weights": weights,
            "test": report["official_test"], "unseen": report["unseen_speakers"],
            "baseline": report["majority_baseline"], "top_terms": report["top_terms"]}


if __name__ == "__main__":
    data = site_data(joblib.load("artifacts/model.joblib"), json.loads(Path("reports/metrics.json").read_text()))
    Path("docs/data.json").write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    print("wrote docs/data.json", len(data["terms"]), "terms")
