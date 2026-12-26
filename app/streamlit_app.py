import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from liar import audit, classify, sample  # noqa: E402
from liar.read import LABELS, normalize  # noqa: E402

st.set_page_config(page_title="LIAR label classifier", layout="wide")
st.title("Which LIAR label does this wording resemble?")
st.info("This is a language benchmark, not a fact checker. It has never seen any evidence about your claim. "
        "Check claims against sources.")


@st.cache_resource
def load():
    path = ROOT / "artifacts" / "model.joblib"
    if path.exists():
        report = json.loads((ROOT / "reports" / "metrics.json").read_text())
        return joblib.load(path), report, False  # only ever load the file this repo trained
    return *classify.run(sample.make(), {}), True


bundle, report, demo = load()
if demo:
    st.warning("No trained model found: using a demo model fitted on invented claims. Run the training command.")
one, results = st.tabs(["One claim", "How well does it do?"])

with one:
    text = st.text_area("A short claim in English", "The city did not raise the library budget by 12 percent.",
                        max_chars=2000)
    if st.button("Classify"):
        r = classify.predict(bundle, [text])[0]
        if r["label"] is None:
            st.write("Not enough known text to say anything.")
        else:
            a, b, c = st.columns(3)
            a.metric("Closest label", r["label"])
            b.metric("Runner-up", r["runner_up"])
            c.metric("Decision margin", f"{r['margin']:.3f}", r["status"], delta_color="off", delta_arrow="off")
            st.caption(f"Margins under {bundle['min_margin']:.3f} are reported as too close to call. "
                       "A margin is not a probability.")
            st.subheader("Wording that pushed towards or away from this label")
            st.dataframe(pd.DataFrame(audit.term_effects(bundle, normalize(text), r["label"])))

with results:
    rows = {"always the most common label": report["majority_baseline"], "official test": report["official_test"],
            "speakers never seen in training": report["unseen_speakers"]}
    st.dataframe(pd.DataFrame(rows).T[["macro_f1", "balanced_accuracy", "accuracy"]].astype(float).round(3))
    st.subheader("Official test: actual label (rows) against predicted label (columns)")
    st.dataframe(pd.DataFrame(report["official_test"]["confusion"], index=LABELS, columns=LABELS))
    st.subheader("Strongest terms per label")
    st.dataframe(pd.DataFrame(report["top_terms"]))
