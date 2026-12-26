import io
import zipfile

import pytest

from liar import audit, classify, read, sample


@pytest.fixture(scope="module")
def trained():
    return classify.run(sample.make(), {})


def row(label, text, speaker="someone"):
    return "\t".join(["1.json", label, text, "topic", speaker] + ["x"] * 9) + "\n"


def test_parser_keeps_quotes_negation_and_numbers():
    raw = row("false", 'He said "we did  not spend 5%') + row("true", "") + row("half-true", 'ok" then')
    table, missing = read.parse(io.StringIO(raw))
    assert missing == 1
    assert table["statement"].tolist() == ['He said "we did not spend 5%', 'ok" then']
    with pytest.raises(ValueError, match="maybe"):
        read.parse(io.StringIO(row("maybe", "text")))


def test_load_reads_all_three_files(tmp_path):
    with zipfile.ZipFile(tmp_path / "x.zip", "w") as z:
        for s in read.SPLITS:
            z.writestr(f"{s}.tsv", row("true", "Same words!"))
    tables, _ = read.load(tmp_path / "x.zip")
    assert read.collisions(tables) == {"train/valid": 1, "train/test": 1, "valid/test": 1}


def test_speaker_does_not_change_the_result(trained):
    t = sample.make(30, seed=5)["test"]
    a = classify.evaluate(trained[0], t)
    assert a == classify.evaluate(trained[0], t.assign(speaker="someone else"))


def test_empty_and_unknown_text_get_no_label(trained):
    bundle, _ = trained
    for r in classify.predict(bundle, ["", "   ", "\u4f60\u597d", None]):
        assert r["status"] == "insufficient text" and r["label"] is None


def test_negation_reaches_the_model():
    vec = classify.vectorize.make("words").fit(["taxes did not rise", "taxes did not rise", "taxes did rise"] * 2)
    assert (vec.transform(["taxes did not rise"]) != vec.transform(["taxes did rise"])).nnz


def test_vocabulary_is_fixed_after_training(trained):
    vec = trained[0]["vectorizer"]
    before = dict(vec.vocabulary_)
    classify.predict(trained[0], ["entirely novel zebra wording"])
    assert vec.vocabulary_ == before


def test_speaker_split_is_disjoint():
    parts = classify.speaker_split(sample.make()["train"])
    s = [set(p["speaker"]) for p in parts]
    assert not (s[0] & s[1] or s[0] & s[2] or s[1] & s[2]) and all(s)


def test_answers_and_audit(trained):
    bundle, report = trained
    r = classify.predict(bundle, ["Item 3: park funding doubled last year."])[0]
    assert r["label"] in read.LABELS and r["label"] != r["runner_up"] and r["margin"] >= 0
    assert audit.term_effects(bundle, "park funding doubled", r["label"])
    assert 0 < report["official_test"]["abstention"]["coverage"] < 1
