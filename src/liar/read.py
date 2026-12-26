"""Read the headerless LIAR files. Speaker details stay in an audit table, away from the model."""
import re
import zipfile

import pandas as pd

# Ordered from least to most accurate, as rated by PolitiFact.
LABELS = ["pants-fire", "false", "barely-true", "half-true", "mostly-true", "true"]
SPLITS = ["train", "valid", "test"]


def normalize(text):
    """Collapse whitespace only: negation, numbers and punctuation carry meaning here."""
    return re.sub(r"\s+", " ", text).strip() if isinstance(text, str) else ""


def parse(handle):
    """Return (id, label, statement, speaker) rows and how many had no statement."""
    # QUOTE_NONE: the file has stray quotation marks that would otherwise merge rows
    raw = pd.read_csv(handle, sep="\t", header=None, quoting=3, usecols=[0, 1, 2, 4], dtype=str)
    raw.columns = ["id", "label", "statement", "speaker"]
    unknown = set(raw["label"].dropna()) - set(LABELS)
    if unknown or raw["label"].isna().any():
        raise ValueError(f"Unexpected or missing labels: {sorted(unknown)}")
    raw["statement"] = raw["statement"].map(normalize)
    raw["speaker"] = raw["speaker"].fillna("unknown")
    empty = raw["statement"] == ""
    return raw[~empty].reset_index(drop=True), int(empty.sum())


def load(path):
    """Return ({split: table}, {split: missing statements})."""
    tables, missing = {}, {}
    with zipfile.ZipFile(path) as z:
        for s in SPLITS:
            with z.open(f"{s}.tsv") as f:
                tables[s], missing[s] = parse(f)
    return tables, missing


def collisions(tables):
    """Statements that appear in two splits once case and punctuation are ignored."""
    keys = {s: set(t["statement"].str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip())
            for s, t in tables.items()}
    names = list(keys)
    return {f"{a}/{b}": len(keys[a] & keys[b]) for i, a in enumerate(names) for b in names[i + 1:]}
