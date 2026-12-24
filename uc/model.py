"""Gene selection, scoring and evaluation."""

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score


def effect(expression, outcome):
    """Hedges' g (responders minus non-responders) and its variance for each gene."""
    outcome = np.asarray(outcome, dtype=bool)
    yes, no = expression.loc[:, outcome], expression.loc[:, ~outcome]
    n1, n0 = yes.shape[1], no.shape[1]
    pooled = np.sqrt(((n1 - 1) * yes.var(axis=1) + (n0 - 1) * no.var(axis=1)) / (n1 + n0 - 2))
    g = (yes.mean(axis=1) - no.mean(axis=1)) / pooled * (1 - 3 / (4 * (n1 + n0) - 9))
    return g, (n1 + n0) / (n1 * n0) + g**2 / (2 * (n1 + n0))


def select_genes(cohorts, n_genes):
    """Combine effects over cohorts (inverse variance) and keep the strongest genes.

    `cohorts` is a list of (expression, outcome). Returns z scores of the chosen genes;
    positive means higher in responders.
    """
    effects = [effect(x, y) for x, y in cohorts]
    weights = [1 / v for _, v in effects]
    total = sum(weights)
    z = sum(g * w for (g, _), w in zip(effects, weights, strict=True)) / total * np.sqrt(total)
    z = z.replace([np.inf, -np.inf], np.nan).dropna()
    return z[z.abs().sort_values(ascending=False).index[:n_genes]]


def score(expression, genes):
    """Signed mean of standardised expression. Higher means response is more likely."""
    return expression.loc[genes.index].mul(np.sign(genes), axis=0).mean()


def auc_interval(outcome, values, n_bootstrap, seed):
    """AUC with a 95% bootstrap interval, resampled within outcome groups."""
    outcome, values = np.asarray(outcome, dtype=bool), np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    yes, no = values[outcome], values[~outcome]
    truth = np.r_[np.ones(len(yes)), np.zeros(len(no))]
    draws = [
        roc_auc_score(truth, np.r_[rng.choice(yes, len(yes)), rng.choice(no, len(no))])
        for _ in range(n_bootstrap)
    ]
    low, high = np.quantile(draws, [0.025, 0.975])
    return {
        "patients": len(outcome),
        "responders": int(outcome.sum()),
        "auc": roc_auc_score(outcome, values),
        "low": low,
        "high": high,
        "pvalue": mannwhitneyu(yes, no).pvalue,
    }


def cross_validate(cohorts, n_genes, n_splits, seed):
    """Out-of-fold scores with gene selection repeated inside every fold."""
    from sklearn.model_selection import StratifiedKFold

    folds = []
    for expression, outcome in cohorts:
        splitter = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
        folds.append(list(splitter.split(expression.T, outcome)))
    result = [pd.Series(index=x.columns, dtype=float) for x, _ in cohorts]
    for k in range(n_splits):
        train = [
            (x.iloc[:, f[k][0]], np.asarray(y)[f[k][0]]) for (x, y), f in zip(cohorts, folds, strict=True)
        ]
        genes = select_genes(train, n_genes)
        for i, ((x, _), f) in enumerate(zip(cohorts, folds, strict=True)):
            held_out = x.columns[f[k][1]]
            result[i][held_out] = score(x[held_out], genes)
    return result
