from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

SEED = 20261224
N_GENES = 50  # fixed before the test cohorts were scored
N_BOOTSTRAP = 2000
N_RANDOM = 1000

SERIES = ["GSE16879", "GSE14580", "GSE12251", "GSE23597", "GSE212849", "GSE92415", "GSE73661"]
PLATFORMS = {"GPL570": "GPLnnn", "GPL6244": "GPL6nnn"}
GEO = "https://ftp.ncbi.nlm.nih.gov/geo"

TRAINING = ["Leuven", "ACT-1"]
# name: (label, role)
COHORTS = {
    "Leuven": ("Leuven, infliximab", "training"),
    "ACT-1": ("ACT-1, infliximab", "training"),
    "PROgECT": ("PROgECT, golimumab", "test"),
    "PURSUIT": ("PURSUIT, golimumab", "test"),
    "PURSUIT placebo": ("PURSUIT, placebo", "comparison"),
    "ACT-1 placebo": ("ACT-1, placebo", "comparison"),
    "GEMINI": ("GEMINI, vedolizumab", "comparison"),
}
PUBLISHED_MARKERS = ["OSM", "TREM1", "IL13RA2", "TNFRSF11B"]
