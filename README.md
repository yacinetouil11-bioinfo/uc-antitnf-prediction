# Can a biopsy predict who responds to anti-TNF therapy in ulcerative colitis?

Many patients with ulcerative colitis do not heal on anti-TNF drugs. Published studies report gene signatures in the colon, measured before treatment, that predict the response. This project trains such a signature on two infliximab cohorts and tests it in patients from other trials.

The short answer is: only weakly. A 50-gene signature that looks very accurate in the training cohorts has an AUC of about 0.67 in new patients, and it also predicts healing on a drug that does not act on TNF ([report](report/report.pdf)).

![AUC in every cohort](figures/01_performance.png)

## Results

| Cohort | Treatment | Outcome | AUC (95% interval) |
|---|---|---|---|
| Leuven, cross-validated | Infliximab | Healing, week 4-6 | 0.88 |
| ACT-1, cross-validated | Infliximab | Healing, week 8 | 0.95 |
| PROgECT (main test) | Golimumab | Healing, week 6 | 0.67 (0.54 to 0.78) |
| PURSUIT | Golimumab | Clinical response, week 6 | 0.68 (0.54 to 0.81) |
| PURSUIT | Placebo | Clinical response, week 6 | 0.56 (0.32 to 0.80) |
| ACT-1 | Placebo | Clinical response, week 8 | 0.65 (0.28 to 0.93) |
| GEMINI | Vedolizumab | Healing, week 6 | 0.80 (0.61 to 0.95) |

- The signature recovers genes known from earlier studies, such as `IL11`, `IL13RA2`, `STC1`, `PTGS2` and `TREM1`. All 50 are lower in responders.
- Vedolizumab blocks an integrin, not TNF, and the score predicts healing there too. It may simply measure how inflamed the tissue is.
- In PROgECT, 63% of 1,000 random 50-gene sets do as well as the signature, against 2% in PURSUIT.
- The score may still help to find patients who are unlikely to heal: 2 of 28 patients in the lowest third of PROgECT healed. This was not a planned test.

![Random gene sets and healing by score](figures/02_random_sets_and_healing.png)

## The same patients under different names

Four GEO series on infliximab look like four studies. Comparing the arrays shows that they are two: all 24 biopsies in GSE14580 are also in GSE16879, and all 23 arrays in GSE12251 are also in GSE23597. Training on one and testing on its copy would give a false confirmation. Only one series of each pair is used for treated patients.

## Data

| Cohort | GEO series | Patients used |
|---|---|---|
| Leuven | [GSE16879](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE16879) | 24 |
| ACT-1 | [GSE12251](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE12251), placebo from [GSE23597](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE23597) | 22 and 13 |
| PROgECT | [GSE212849](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE212849) | 84 |
| PURSUIT | [GSE92415](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE92415) | 59 and 28 on placebo |
| GEMINI | [GSE73661](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE73661) | 27 |

## Methods

1. Keep biopsies taken before treatment. Use one probe per gene, convert each sample to rank-based normal scores, and standardise each gene within a cohort. No outcome data are used in this step.
2. In the two training cohorts, compute Hedges' g per gene, combine it by inverse variance, and keep the 50 strongest genes. The score is their signed mean. The number of genes was fixed before the test cohorts were scored.
3. Cross-validation repeats the gene selection inside every fold.
4. Test cohorts are scored with the fixed signature. Intervals are from 2,000 bootstrap samples.
5. Random sets of 50 genes, with directions learned from the same training data, show what any gene set can reach.

## Usage

Python 3.12, about a minute after installation, plus about 155 MB of downloads.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py
pytest
```

## Limitations

- The outcomes are not identical. Training and PROgECT use healing, PURSUIT uses clinical response.
- The placebo arms and the vedolizumab cohort are small. The difference between golimumab and placebo in PURSUIT is uncertain (AUC difference 0.12, 95% interval -0.14 to 0.39).
- Genes are standardised within each cohort, so the score cannot be applied to a single new patient as it is.
- Shared patients were checked only between series measured on the same array. The infliximab patients in GSE73661 come from the same centre as the training cohort and were left out.
- One simple model was tested. A different method or more training patients might do better.
- This is a research analysis and not a clinical test.

## References

- Arijs I et al. 2009, *Gut*, PMID [19700435](https://pubmed.ncbi.nlm.nih.gov/19700435/) (GSE14580, GSE12251)
- Arijs I et al. 2009, *PLoS One*, PMID [19956723](https://pubmed.ncbi.nlm.nih.gov/19956723/) (GSE16879)
- Toedter G et al. 2011, *Am J Gastroenterol*, PMID [21448149](https://pubmed.ncbi.nlm.nih.gov/21448149/) (GSE23597)
- Arijs I et al. 2018, *Gut*, PMID [27802155](https://pubmed.ncbi.nlm.nih.gov/27802155/) (GSE73661)
- Sandborn WJ et al. 2014, *Gastroenterology*, PMID [23735746](https://pubmed.ncbi.nlm.nih.gov/23735746/) (GSE92415)
- Pavlidis P et al. 2022, *Cell Rep*, PMID [36170836](https://pubmed.ncbi.nlm.nih.gov/36170836/) (GSE212849)

Code: MIT licence.
