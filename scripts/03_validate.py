"""Score cohorts that were not used for training.

Main test: PROgECT, same outcome as in training (mucosal healing).
Second test: PURSUIT golimumab arm (clinical response).
Placebo and vedolizumab arms show whether the score is specific to anti-TNF drugs.
"""

import numpy as np
import pandas as pd
from scipy.stats import chi2, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from uc.config import COHORTS, DATA, N_BOOTSTRAP, N_RANDOM, PUBLISHED_MARKERS, RESULTS, SEED, TRAINING
from uc.model import auc_interval, score, select_genes

patients = pd.read_csv(RESULTS / "patients.csv", index_col="sample")
genes = pd.read_csv(RESULTS / "signature.csv", index_col="gene")["z"]
expression = {name: pd.read_pickle(DATA / f"{name}.pkl") for name in COHORTS}
outcome = {name: patients.loc[x.columns, "response"].astype(bool) for name, x in expression.items()}
scores = {name: score(x, genes) for name, x in expression.items()}
new = [name for name in COHORTS if name not in TRAINING]

performance = pd.DataFrame(
    {name: auc_interval(outcome[name], scores[name], N_BOOTSTRAP, SEED) for name in new}
).T.rename_axis("cohort")
performance.to_csv(RESULTS / "validation.csv")
pd.concat(
    [pd.DataFrame({"cohort": n, "score": scores[n], "response": outcome[n]}) for n in COHORTS]
).rename_axis("sample").to_csv(RESULTS / "scores.csv")

# Healing rate in thirds of the score
thirds = pd.DataFrame({"response": outcome["PROgECT"], "score": scores["PROgECT"]})
thirds["third"] = pd.qcut(thirds["score"], 3, labels=["low", "middle", "high"])
thirds.groupby("third", observed=True)["response"].agg(["size", "sum", "mean"]).to_csv(RESULTS / "thirds.csv")

# Single published markers. High expression means a poor response, so the sign is reversed.
markers = pd.DataFrame(
    {n: {g: roc_auc_score(outcome[n], -expression[n].loc[g]) for g in PUBLISHED_MARKERS} for n in new[:2]}
)
markers.rename_axis("gene").to_csv(RESULTS / "markers.csv")

# Random gene sets of the same size, with directions learned from the training cohorts
training = [(expression[n], outcome[n]) for n in TRAINING]
everything = select_genes(training, len(expression["Leuven"]))
rng = np.random.default_rng(SEED)
random_auc = []
for _ in range(N_RANDOM):
    chosen = everything.iloc[rng.choice(len(everything), len(genes), replace=False)]
    random_auc.append({n: roc_auc_score(outcome[n], score(expression[n], chosen)) for n in new[:2]})
pd.DataFrame(random_auc).to_csv(RESULTS / "random_signatures.csv", index=False)

# Is the score better in the golimumab arm than in the placebo arm of the same trial?
draws = []
for _ in range(N_BOOTSTRAP):
    auc = {}
    for name in ["PURSUIT", "PURSUIT placebo"]:
        y, s = outcome[name].to_numpy(), scores[name].to_numpy()
        yes, no = rng.choice(s[y], y.sum()), rng.choice(s[~y], (~y).sum())
        auc[name] = roc_auc_score(np.r_[np.ones(len(yes)), np.zeros(len(no))], np.r_[yes, no])
    draws.append(auc["PURSUIT"] - auc["PURSUIT placebo"])
low, high = np.quantile(draws, [0.025, 0.975])

# Does the score add anything to clinical severity (Mayo score)?
mayo = patients.loc[expression["PURSUIT"].columns, "mayo"]
known = mayo.notna().to_numpy()
y = outcome["PURSUIT"].to_numpy()[known]
clinical = mayo.to_numpy()[known, None]
both = np.column_stack([clinical, scores["PURSUIT"].to_numpy()[known]])


def deviance(x):
    fit = LogisticRegression(C=np.inf, max_iter=1000).fit(x, y)
    return 2 * log_loss(y, fit.predict_proba(x)[:, 1], normalize=False)


summary = {
    "auc_difference_golimumab_minus_placebo": performance.loc["PURSUIT", "auc"]
    - performance.loc["PURSUIT placebo", "auc"],
    "auc_difference_low": low,
    "auc_difference_high": high,
    "mayo_auc": roc_auc_score(y, -clinical[:, 0]),
    "mayo_score_spearman": spearmanr(clinical[:, 0], both[:, 1])[0],
    "added_to_mayo_pvalue": chi2.sf(deviance(clinical) - deviance(both), 1),
}
for name in new[:2]:
    better = np.mean([r[name] >= performance.loc[name, "auc"] for r in random_auc])
    summary[f"random_signatures_at_least_as_good_{name}"] = better
    summary[f"random_signatures_median_auc_{name}"] = np.median([r[name] for r in random_auc])
pd.Series(summary, name="value").rename_axis("measure").to_csv(RESULTS / "specificity.csv")

print(performance)
print(pd.read_csv(RESULTS / "thirds.csv"))
print(markers)
print(pd.Series(summary))
