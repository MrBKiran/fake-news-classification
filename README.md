# Fake News Classification

**Live page:** https://mrbkiran.github.io/fake-news-classification/

## What it does

The LIAR dataset holds about 12,800 short political claims, each rated by PolitiFact on a six-step scale from "pants-fire" to "true". This project reads only the wording of a claim and guesses which of the six labels it was given. It shows the runner-up label, says "too close to call" when the two are close, and lists the words that pushed the guess.

**It is not a fact checker.** It never sees evidence. The results below show how little the wording alone reveals, and that is the main finding.

## Architecture

```mermaid
flowchart TD
    zip[("LIAR zip")] --> read["read.py<br/>parse and check labels"]
    read -->|statement only| vec["vectorize.py<br/>TF-IDF on words or characters"]
    read -->|speaker| split["speaker-disjoint split"]
    vec --> classify["classify.py<br/>logistic and linear SVM,<br/>tuned on validation"]
    split --> classify
    classify --> audit["audit.py<br/>terms and confusions"]
    classify --> model[("artifacts/model.joblib")]
    audit --> report[("reports/metrics.json")]
    model --> app["Streamlit app"]
    report --> app
    model --> export["export.py<br/>term weights"]
    report --> export
    export --> json[("docs/data.json")]
    json --> page["Web page<br/>guesses in the browser"]
```

| File | What it does |
|---|---|
| `src/liar/read.py` | Parses the headerless files, checks labels, and counts claims repeated across splits |
| `src/liar/vectorize.py` | Word pairs or 3-5 character pieces. Vocabulary comes from training text only |
| `src/liar/classify.py` | Tries 16 combinations, sets the "too close to call" rule, evaluates and predicts |
| `src/liar/audit.py` | Strongest terms per label, common mix-ups, and why one claim got its label |
| `src/liar/sample.py` | Invented claims for the tests and the demo |
| `src/liar/export.py` | Writes the term weights and results for the web page |
| `app/streamlit_app.py` | Try a claim, or read the results |
| `docs/` | The web page: the same classifier in JavaScript |

Speaker, party and credibility history are never given to the model.

## Setup (Windows PowerShell, Python 3.11)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m liar.classify
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

Tests run offline on invented examples and need no account.

## Web page

`docs/` is a static page. It runs the classifier in the browser, so the claim you type never leaves it. It holds single terms and their weights, not statements.

```
python -m http.server -d docs
```

Then open http://localhost:8000. To refresh the page's data, run `python -m liar.export` with `PYTHONPATH=src` after the steps above. `tests/test_site.py` checks the page against the Python code and needs Node.

## Data

Download [liar_dataset.zip](https://www.cs.ucsb.edu/~william/data/liar_dataset.zip) (William Yang Wang, [ACL 2017](https://aclanthology.org/P17-2067/)) to `data/raw/liar_dataset.zip`. It is for research use only and the original sources keep the copyright, so no statements are committed here.

## Results

Chosen on validation: TF-IDF on words and word pairs with a linear SVM (C = 0.01).

| evaluation | macro-F1 | balanced accuracy | accuracy |
|---|---|---|---|
| always guess "half-true" | 0.057 | 0.167 | 0.208 |
| official test (1,283 claims) | 0.239 | 0.244 | 0.242 |
| speakers never seen in training (1,659 claims) | 0.229 | 0.235 | 0.232 |

- The model beats guessing, but it is wrong about three times out of four.
- Answering only the clearest half of claims raises accuracy to 29% on the official test and 25% on unseen speakers.
- The most common mistake is between neighbours: "half-true" read as "mostly-true".
- The strongest terms are topics and names, such as "obamacare" and "wisconsin". The model learns who and what gets rated, not what is true.
- 6 validation claims and 5 test claims also appear in training. The official splits are kept as published.

Full run record: `reports/metrics.json`.

## Limitations

The claims are historical, English and mostly about US politics. The decision margin is not a probability. Do not use the output to judge a real claim or person.
