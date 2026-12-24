"""Choose the genes using the two infliximab cohorts only."""

import pandas as pd

from uc.config import DATA, N_BOOTSTRAP, N_GENES, RESULTS, SEED, TRAINING
from uc.model import auc_interval, cross_validate, score, select_genes

patients = pd.read_csv(RESULTS / "patients.csv", index_col="sample")
cohorts = []
for name in TRAINING:
    expression = pd.read_pickle(DATA / f"{name}.pkl")
    cohorts.append((expression, patients.loc[expression.columns, "response"].astype(bool)))

genes = select_genes(cohorts, N_GENES)
genes.rename_axis("gene").rename("z").to_csv(RESULTS / "signature.csv")

rows = []
held_out = cross_validate(cohorts, N_GENES, n_splits=5, seed=SEED)
for name, (expression, outcome), out in zip(TRAINING, cohorts, held_out, strict=True):
    resubstituted = auc_interval(outcome, score(expression, genes), N_BOOTSTRAP, SEED)
    rows.append({"cohort": name, "estimate": "same patients", **resubstituted})
    rows.append(
        {"cohort": name, "estimate": "cross-validated", **auc_interval(outcome, out, N_BOOTSTRAP, SEED)}
    )
table = pd.DataFrame(rows)
table.to_csv(RESULTS / "training_performance.csv", index=False)
print(table.round(3))
print("higher in responders:", genes.index[genes > 0].tolist())
print("lower in responders:", genes.index[genes < 0].tolist())
