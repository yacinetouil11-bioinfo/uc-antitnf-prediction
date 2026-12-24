"""Reading GEO files and putting cohorts on a common scale."""

import gzip
import urllib.request

import numpy as np
import pandas as pd
from scipy.stats import norm

from uc.config import GEO, PLATFORMS, RAW


def fetch(url, path):
    if not path.exists():
        partial = path.with_name(path.name + ".part")
        urllib.request.urlretrieve(url, partial)
        partial.rename(path)
    return path


def read_series(accession):
    """Expression (probes x samples) and sample information of a GEO series."""
    name = f"{accession}_series_matrix.txt.gz"
    path = fetch(f"{GEO}/series/{accession[:-3]}nnn/{accession}/matrix/{name}", RAW / name)
    fields = []
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("!series_matrix_table_begin"):
                break
            if line.startswith("!Sample_"):
                fields.append([v.strip('"') for v in line.rstrip("\n").split("\t")])
        expression = pd.read_csv(handle, sep="\t", index_col=0, comment="!", na_values=["null"])

    single = {f[0]: f[1:] for f in fields}
    info = pd.DataFrame({"title": single["!Sample_title"]}, index=single["!Sample_geo_accession"])
    # The same key can be in different rows for different samples, so read cell by cell
    for field in fields:
        if field[0].startswith("!Sample_characteristics"):
            for sample, text in zip(info.index, field[1:], strict=True):
                if ": " in text:
                    key, value = text.split(": ", 1)
                    info.loc[sample, key.lower()] = value
    return expression, info


def read_annotation(platform):
    """Gene symbol of each probe. Probes that match several genes are left out."""
    name = f"{platform}.annot.gz"
    path = fetch(f"{GEO}/platforms/{PLATFORMS[platform]}/{platform}/annot/{name}", RAW / name)
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("!platform_table_begin"):
                break
        table = pd.read_csv(handle, sep="\t", usecols=["ID", "Gene symbol"], dtype=str)
    symbol = table.dropna().set_index("ID")["Gene symbol"]
    return symbol[~symbol.str.contains("///", regex=False)]


def to_genes(expression, symbol):
    """Keep one probe per gene, the one with the highest average rank."""
    expression = expression.loc[expression.index.isin(symbol.index)].dropna()
    order = expression.rank().mean(axis=1).sort_values(ascending=False).index
    genes = symbol[order]
    best = genes[~genes.duplicated()]
    return expression.loc[best.index].set_axis(best.to_numpy())


def rank_normalise(expression):
    """Replace values by normal scores of their rank within each sample.

    The studies use different arrays and processing, so only the order is comparable.
    """
    ranks = expression.rank(axis=0)
    return pd.DataFrame(
        norm.ppf((ranks - 0.5) / len(expression)), index=expression.index, columns=expression.columns
    )


def standardise(expression):
    """Mean 0 and SD 1 per gene within a cohort. Uses no outcome data."""
    centred = expression.sub(expression.mean(axis=1), axis=0)
    return centred.div(expression.std(axis=1).replace(0, np.nan), axis=0).fillna(0.0)


def best_matches(first, second):
    """Highest correlation of each sample in `first` with any sample in `second`."""
    common = first.index.intersection(second.index)

    def centred_ranks(table):
        ranks = table.loc[common].rank()
        return ranks.sub(ranks.mean(axis=1), axis=0)

    n = first.shape[1]
    matrix = np.corrcoef(centred_ranks(first).T, centred_ranks(second).T)[:n, n:]
    return pd.Series(matrix.max(axis=1), index=first.columns)
