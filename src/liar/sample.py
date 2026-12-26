"""Invented claims for tests and the demo. The labels are arbitrary and mean nothing about truth."""
import numpy as np
import pandas as pd

from .read import LABELS, SPLITS

TOPICS = ["the bridge budget", "library opening hours", "the new bus route", "park funding", "school lunches",
          "the water plant"]
VERBS = ["doubled", "never changed", "fell sharply", "rose by 12 percent", "did not pass", "was approved"]


def make(n=240, seed=0):
    rng = np.random.default_rng(seed)
    tables = {}
    for k, s in enumerate(SPLITS):
        i, noise = rng.integers(0, 6, n), rng.integers(0, 6, n)
        tables[s] = pd.DataFrame({
            "id": [f"fake-{s}-{j}" for j in range(n)], "label": [LABELS[v] for v in i],
            "statement": [f"Item {rng.integers(1000)}: {TOPICS[a]} {VERBS[b]} last year." for a, b in zip(noise, i)],
            "speaker": [f"speaker-{v}" for v in rng.integers(0, 30, n)]})
    return tables
