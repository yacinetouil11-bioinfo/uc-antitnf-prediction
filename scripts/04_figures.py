import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from uc.config import COHORTS, FIGURES, RESULTS

FIGURES.mkdir(exist_ok=True)
INK, GREY, LIGHT = "#191919", "#666666", "#c4c4c4"
BLUE, ORANGE = "#257de0", "#f47230"

plt.rcParams.update(
    {
        "font.family": ["Arial", "DejaVu Sans"],
        "font.size": 9.5,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": LIGHT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "xtick.color": GREY,
        "ytick.color": GREY,
        "legend.frameon": False,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)

# Figure 1: AUC in every cohort ------------------------------------------------

training = pd.read_csv(RESULTS / "training_performance.csv")
validation = pd.read_csv(RESULTS / "validation.csv", index_col="cohort")

rows = []
for estimate, colour in [("same patients", LIGHT), ("cross-validated", GREY)]:
    for _, row in training[training["estimate"] == estimate].iterrows():
        rows.append((f"{COHORTS[row['cohort']][0]} ({estimate})", row, colour))
for name, row in validation.iterrows():
    rows.append((COHORTS[name][0], row, BLUE if COHORTS[name][1] == "test" else ORANGE))

positions = [0, 1, 2, 3, 4.8, 5.8, 7.6, 8.6, 9.6]
groups = [
    (-0.75, "Training cohorts"),
    (4.05, "New patients, anti-TNF drug"),
    (6.85, "New patients, other treatment"),
]
fig, ax = plt.subplots(figsize=(9.5, 5))
for y, (_, row, colour) in zip(positions, rows, strict=True):
    ax.plot([row["low"], row["high"]], [y, y], color=colour, linewidth=2, solid_capstyle="round")
    ax.scatter(row["auc"], y, s=70, color=colour, edgecolor="white", linewidth=1, zorder=3)
    ax.text(1.03, y, f"{row['auc']:.2f}", va="center", color=INK)
    ax.text(1.11, y, f"{row['responders']:.0f} of {row['patients']:.0f}", va="center", color=GREY)
for y, title in groups:
    ax.text(0.2, y, title, fontweight="bold", va="center")
ax.text(1.03, -1.4, "AUC", fontweight="bold", va="center")
ax.text(1.11, -1.4, "Responders", fontweight="bold", va="center")
ax.axvline(0.5, color=GREY, linestyle="--", linewidth=0.9)
ax.text(0.505, 10.25, "chance", color=GREY, fontsize=8.5)
ax.set_yticks(positions, [label for label, _, _ in rows], color=INK)
ax.tick_params(axis="y", length=0)
ax.set(xlim=(0.2, 1.01), ylim=(10.5, -1.6), xlabel="AUC with 95% interval")
ax.spines["left"].set_visible(False)
fig.savefig(FIGURES / "01_performance.png")

# Figure 2: random gene sets, and healing by score -----------------------------

random_auc = pd.read_csv(RESULTS / "random_signatures.csv")
thirds = pd.read_csv(RESULTS / "thirds.csv")
fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), width_ratios=[1, 1, 0.9])
bins = np.arange(0.3, 0.901, 0.02)
for ax, name in zip(axes, ["PROgECT", "PURSUIT"], strict=False):
    ours = validation.loc[name, "auc"]
    share = (random_auc[name] >= ours).mean()
    ax.hist(random_auc[name], bins=bins, color=LIGHT, edgecolor="white", linewidth=0.6)
    ax.axvline(ours, color=BLUE, linewidth=2)
    ax.set(title=name, xlabel="AUC", ylabel="Random gene sets" if name == "PROgECT" else "")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
    ax.text(
        0.02, 0.97, f"{share:.0%} of random sets do\nas well as the signature",
        transform=ax.transAxes, va="top", fontsize=9,
    )  # fmt: skip
axes[0].text(validation.loc["PROgECT", "auc"] + 0.012, axes[0].get_ylim()[1] * 0.72, "signature", color=INK)
bars = axes[2].bar(["Low", "Middle", "High"], 100 * thirds["mean"], color=BLUE, width=0.6)
for bar, row in zip(bars, thirds.itertuples(), strict=True):
    axes[2].text(bar.get_x() + 0.3, bar.get_height() + 1, f"{row.sum} of {row.size}", ha="center")
axes[2].set(
    title="PROgECT, healing by score",
    xlabel="Third of the score",
    ylabel="Healed at week 6 (%)",
    ylim=(0, 45),
)
fig.tight_layout(w_pad=2)
fig.savefig(FIGURES / "02_random_sets_and_healing.png")

# Figure 3: shared patients, and the signature ---------------------------------

pairs = pd.read_csv(RESULTS / "duplicates.csv")
names = ["GSE16879", "GSE14580", "GSE12251", "GSE23597", "GSE212849"]
matrix = pd.DataFrame(np.nan, index=names[1:], columns=names[:-1])
for row in pairs.itertuples():
    matrix.loc[row.second, row.first] = row.duplicates
genes = pd.read_csv(RESULTS / "signature.csv", index_col="gene")["z"].head(20)[::-1]

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), width_ratios=[1.1, 1])
for (i, j), value in np.ndenumerate(matrix.to_numpy()):
    if not np.isnan(value):
        left.add_patch(plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, color=ORANGE if value else "#f3f3f3"))
        left.text(j, i, f"{value:.0f}", ha="center", va="center", fontweight="bold" if value else "normal")
left.set_xticks(range(4), matrix.columns)
left.set_yticks(range(4), matrix.index)
left.tick_params(length=0)
left.spines[:].set_visible(False)
left.set(title="Biopsies found in both GEO series", xlim=(-0.5, 3.5), ylim=(3.5, -0.5))
right.hlines(range(len(genes)), 0, genes, color=LIGHT, linewidth=1.5)
right.scatter(genes, range(len(genes)), color=BLUE, s=34, zorder=3)
right.set_yticks(range(len(genes)), genes.index, style="italic", color=INK, fontsize=8.5)
right.tick_params(axis="y", length=0)
right.set(title="Top 20 of the 50 signature genes", xlabel="z score (negative = lower in responders)")
right.set_xlim(genes.min() * 1.08, 0)
fig.tight_layout(w_pad=3)
fig.savefig(FIGURES / "03_duplicates_and_signature.png")
