"""The web page in docs/ must give the same answers as the Python code. Needs Node; skipped without it."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from liar import audit, classify, sample
from liar.export import site_data

ROOT = Path(__file__).parents[1]
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="Node is not installed")


def js(expression, data):
    code = ("const M=require('./docs/model.js');const d=JSON.parse(require('fs').readFileSync(0,'utf8'));"
            f"console.log(JSON.stringify({expression}))")
    out = subprocess.run(["node", "-e", code], input=json.dumps(data), capture_output=True, text=True,
                         encoding="utf-8", check=True, cwd=ROOT)
    return json.loads(out.stdout)


def test_browser_answers_match_python():
    tables = sample.make()
    bundle, report = classify.run(tables, {})
    if bundle["config"]["text"] != "words":  # invented data may favour characters; the page needs words
        vec = classify.vectorize.make("words")
        clf = classify.estimator("svm", 0.1).fit(vec.fit_transform(tables["train"]["statement"]), tables["train"]["label"])
        bundle = {**bundle, "vectorizer": vec, "model": clf, "config": {"text": "words"}}
    texts = tables["test"]["statement"].tolist()[:60] + ["", "zebra", "\u4f60\u597d", "Park FUNDING, park funding; did not pass!"]
    got = js("d.texts.map(t => M.predict(d.m, t))", {"m": site_data(bundle, report), "texts": texts})
    for text, g, w in zip(texts, got, classify.predict(bundle, texts)):
        assert (g["status"], g["label"], g["runner_up"]) == (w["status"], w["label"], w["runner_up"])
        if w["label"]:
            assert g["margin"] == pytest.approx(w["margin"], abs=1e-4)
            want = {r["term"]: r["push"] for r in audit.term_effects(bundle, text, w["label"], n=99)}
            assert all(t["push"] == pytest.approx(want[t["term"]], abs=1e-4) for t in g["terms"])
