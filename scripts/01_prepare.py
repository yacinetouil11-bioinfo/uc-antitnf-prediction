"""Build one gene table and one outcome table per cohort, and look for shared patients."""

import pandas as pd

from uc.config import COHORTS, DATA, RAW, RESULTS, SERIES
from uc.data import best_matches, rank_normalise, read_annotation, read_series, standardise, to_genes

RAW.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(exist_ok=True)

series = {accession: read_series(accession) for accession in SERIES}
symbols = {platform: read_annotation(platform) for platform in ["GPL570", "GPL6244"]}


def before_treatment(accession):
    info = series[accession][1]
    if accession in ("GSE16879", "GSE14580"):
        time = info["before or after first infliximab treatment"]
        return info.index[(info["disease"] == "UC") & time.str.startswith("Before")]
    if accession == "GSE23597":
        return info.index[info["time"] == "W0"]
    return info.index


# The same patient can be in two GEO series. Compare the arrays themselves.
pairs = []
checked = ["GSE16879", "GSE14580", "GSE12251", "GSE23597", "GSE212849"]
for i, first in enumerate(checked):
    for second in checked[i + 1 :]:
        match = best_matches(
            series[first][0][before_treatment(first)], series[second][0][before_treatment(second)]
        )
        pairs.append((first, second, len(match), int((match > 0.9).sum()), match.median()))
pd.DataFrame(
    pairs, columns=["first", "second", "samples_in_first", "duplicates", "median_best_correlation"]
).to_csv(RESULTS / "duplicates.csv", index=False)

outcomes = {}

info = series["GSE16879"][1].loc[before_treatment("GSE16879")]
outcomes["Leuven"] = ("GSE16879", (info["response to infliximab"] == "Yes").rename("response").to_frame())

# One patient has two arrays in GSE12251. Keep the first.
info = series["GSE12251"][1]
info = info[~info["title"].str.split("/").str[0].duplicated()]
outcomes["ACT-1"] = ("GSE12251", (info["wk8rsphm"] == "Yes").rename("response").to_frame())

info = series["GSE23597"][1]
info = info[(info["time"] == "W0") & (info["dose"] == "placebo")]
outcomes["ACT-1 placebo"] = ("GSE23597", (info["wk8 response"] == "Yes").rename("response").to_frame())

info = series["GSE212849"][1]
healed = info["mucosal healing at week 6"] == "Y"
outcomes["PROgECT"] = ("GSE212849", healed.rename("response").to_frame())

info = series["GSE92415"][1]
info = info[info["visit"] == "Week 0"]
table = pd.DataFrame(
    {"response": info["wk6response"] == "Yes", "mayo": pd.to_numeric(info["mayo score"], errors="coerce")}
)
outcomes["PURSUIT"] = ("GSE92415", table[info["treatment"] == "golimumab"])
outcomes["PURSUIT placebo"] = ("GSE92415", table[info["treatment"] == "Placebo"])

# Vedolizumab: healing is a Mayo endoscopic subscore of 0 or 1 at week 6
info = series["GSE73661"][1]
start = info[
    (info["week (w)"] == "W0") & info["induction therapy_maintenance therapy"].str.startswith("vdz_")
]
week6 = info[info["week (w)"] == "W6"].set_index("study individual number")["mayo endoscopic subscore"]
later = start["study individual number"].map(week6).dropna()
outcomes["GEMINI"] = ("GSE73661", later.isin(["0", "1"]).rename("response").to_frame())

tables = {}
for name, (accession, outcome) in outcomes.items():
    expression = series[accession][0].copy()
    if accession == "GSE92415":  # the PM array uses the same probe sets with a different ID
        expression.index = expression.index.str.replace("_PM_", "_", regex=False)
    symbol = symbols["GPL6244" if accession == "GSE73661" else "GPL570"]
    expression.index = expression.index.astype(str)
    tables[name] = to_genes(expression, symbol)[outcome.index]

common = sorted(set.intersection(*[set(t.index) for t in tables.values()]))
normal = {name: rank_normalise(t.loc[common]) for name, t in tables.items()}
# Trial arms are standardised together, so that treated and placebo scores stay comparable
arms = [["PURSUIT", "PURSUIT placebo"], ["ACT-1 placebo"], ["ACT-1"], ["Leuven"], ["PROgECT"], ["GEMINI"]]
DATA.mkdir(exist_ok=True)
for group in arms:
    together = standardise(pd.concat([normal[name] for name in group], axis=1))
    for name in group:
        together[normal[name].columns].to_pickle(DATA / f"{name}.pkl")

patients = pd.concat(
    [outcome.assign(cohort=name, series=accession) for name, (accession, outcome) in outcomes.items()]
)
patients.rename_axis("sample").to_csv(RESULTS / "patients.csv")
overview = patients.groupby("cohort")["response"].agg(["size", "sum"]).loc[list(COHORTS)]
print(overview, len(common), "genes")
print(pd.read_csv(RESULTS / "duplicates.csv"))
