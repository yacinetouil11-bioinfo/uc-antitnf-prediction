from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from uc.data import best_matches, rank_normalise, standardise, to_genes
from uc.model import auc_interval, cross_validate, effect, score, select_genes

RESULTS = Path(__file__).resolve().parents[1] / "results"


@pytest.fixture
def cohort():
    """200 genes, 20 patients. Genes g0-g4 are lower in responders."""
    rng = np.random.default_rng(1)
    outcome = np.repeat([True, False], 10)
    values = rng.normal(size=(200, 20))
    values[:5, outcome] -= 3
    names = [f"p{i}" for i in range(20)]
    return standardise(pd.DataFrame(values, [f"g{i}" for i in range(200)], names)), outcome


def test_to_genes_keeps_the_highest_probe():
    expression = pd.DataFrame({"s1": [1, 9, 5], "s2": [2, 8, 5]}, index=["a", "b", "c"])
    genes = to_genes(expression, pd.Series({"a": "X", "b": "X", "c": "Y"}))
    assert genes.loc["X"].tolist() == [9, 8]
    assert sorted(genes.index) == ["X", "Y"]


def test_rank_normalise_ignores_scale():
    x = pd.DataFrame({"s": [1.0, 5.0, 3.0, 10.0]})
    pd.testing.assert_frame_equal(rank_normalise(x), rank_normalise(2**x))


def test_best_matches_finds_the_same_array():
    rng = np.random.default_rng(0)
    a = pd.DataFrame(rng.normal(size=(300, 25))).add_prefix("a")
    b = pd.DataFrame(rng.normal(size=(300, 25))).add_prefix("b")
    b["b4"] = 2 * a["a7"] + 1
    match = best_matches(a, b)
    assert match.index[match > 0.9].tolist() == ["a7"]


def test_effect_direction(cohort):
    g, variance = effect(*cohort)
    assert (g.iloc[:5] < 0).all()
    assert (variance > 0).all()


def test_signature_recovers_planted_genes(cohort):
    genes = select_genes([cohort, cohort], 5)
    assert set(genes.index) == {"g0", "g1", "g2", "g3", "g4"}
    values = score(cohort[0], genes)
    assert values[cohort[1]].min() > values[~cohort[1]].max()


def test_cross_validation_gives_no_signal_on_noise():
    """Selecting genes outside the folds would give an AUC close to 1 here."""
    rng = np.random.default_rng(3)
    aucs = []
    for seed in range(12):
        outcome = np.repeat([True, False], 12)
        noise = standardise(pd.DataFrame(rng.normal(size=(1000, 24))).add_prefix("p"))
        held_out = cross_validate([(noise, outcome)], 20, n_splits=4, seed=seed)[0]
        aucs.append(auc_interval(outcome, held_out, 10, 0)["auc"])
    assert np.mean(aucs) < 0.62


def test_training_and_test_patients_do_not_overlap():
    patients = pd.read_csv(RESULTS / "patients.csv")
    assert not patients["sample"].duplicated().any()
    duplicates = pd.read_csv(RESULTS / "duplicates.csv")
    shared = duplicates[duplicates["duplicates"] > 0][["first", "second"]].to_numpy().tolist()
    assert shared == [["GSE16879", "GSE14580"], ["GSE12251", "GSE23597"]]
    treated = patients[~patients["cohort"].str.contains("placebo")]
    used = set(treated["series"])
    assert not any(set(pair) <= used for pair in shared)


def test_readme_quotes_the_results():
    readme = (RESULTS.parent / "README.md").read_text(encoding="utf-8")
    training = pd.read_csv(RESULTS / "training_performance.csv")
    validation = pd.read_csv(RESULTS / "validation.csv", index_col="cohort")
    specificity = pd.read_csv(RESULTS / "specificity.csv", index_col="measure")["value"]
    thirds = pd.read_csv(RESULTS / "thirds.csv")
    held_out = training[training["estimate"] == "cross-validated"]["auc"]
    expected = [f"| {auc:.2f} |" for auc in held_out]
    expected += [f"| {r.auc:.2f} ({r.low:.2f} to {r.high:.2f}) |" for r in validation.itertuples()]
    expected += [
        f"{specificity['random_signatures_at_least_as_good_PROgECT']:.0%} of 1,000 random",
        f"{specificity['random_signatures_at_least_as_good_PURSUIT']:.0%} in PURSUIT",
        f"{thirds.loc[0, 'sum']} of {thirds.loc[0, 'size']}",
    ]
    missing = [text for text in expected if text not in readme]
    assert not missing
