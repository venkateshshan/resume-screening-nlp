"""Charts for the README. Run after pipeline.py."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT, CH = ROOT / "outputs", ROOT / "charts"
CH.mkdir(exist_ok=True)

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GREY, TEXT, TEXT2 = "#b8b8b8", "#191919", "#666666"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#cccccc",
                     "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 140})

pairs = pd.read_pickle(OUT / "_pairs.pkl")
df = pd.read_pickle(OUT / "_df.pkl")
summary = pd.read_csv(OUT / "model_comparison.csv", index_col=0)
imp = pd.read_csv(OUT / "feature_importance.csv")


def finish(fig, ax, title, sub, name):
    ax.set_title(title, loc="left", fontsize=12.5, color=TEXT, fontweight="bold", pad=22)
    ax.text(0, 1.02, sub, transform=ax.transAxes, color=TEXT2, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(CH / name, facecolor="white")
    plt.close(fig)


# 1. model comparison - NDCG@50 and Precision@50
s = summary.iloc[::-1]
fig, ax = plt.subplots(figsize=(8.4, 5.0))
y = np.arange(len(s))
cols = [BLUE if m == "LightGBM fit model" else GREY for m in s.index]
ax.barh(y + 0.19, s.ndcg_50, height=0.36, color=cols, label="NDCG@50")
ax.barh(y - 0.19, s.precision_50, height=0.36, color=[ORANGE if c == BLUE else "#dddddd" for c in cols],
        label="Precision@50")
for i, (a, b) in enumerate(zip(s.ndcg_50, s.precision_50)):
    ax.text(a + 0.01, i + 0.19, f"{a:.2f}", va="center", fontsize=8.5, color=TEXT)
    ax.text(b + 0.01, i - 0.19, f"{b:.2f}", va="center", fontsize=8.5, color=TEXT2)
ax.set_yticks(y, s.index)
ax.set_xlim(0, 1.1)
ax.xaxis.grid(True, color="#eeeeee")
ax.set_axisbelow(True)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False, fontsize=9)
finish(fig, ax, "Matching quality by method", "Mean over 12 JDs x 5,000 candidates; ML models scored on unseen JDs", "01_model_comparison.png")

# 2. review effort curve
fig, ax = plt.subplots(figsize=(7.6, 4.6))
curves = [("Keyword match (basic ATS)", "keyword_score", GREY),
          ("TF-IDF similarity", "tfidf_sim", YELLOW),
          ("Rule-based fit score", "rule_score", AQUA),
          ("LightGBM fit model (final)", "lgbm_score", BLUE)]
grid = np.linspace(0, 1, 201)
rng = np.random.default_rng(0)
for label, col, color in curves:
    found = []
    for _, g in pairs.groupby("jd_id"):
        sc = g[col].values + rng.uniform(0, 1e-6, len(g))
        order = np.argsort(-sc)
        hits = np.cumsum(g.rel.values[order] == 2) / (g.rel.values == 2).sum()
        found.append(np.interp(grid * len(g), np.arange(1, len(g) + 1), hits))
    m = np.mean(found, axis=0)
    ax.plot(grid * 100, m * 100, color=color, lw=2, label=label)
ax.axhline(90, color="#dddddd", lw=1, ls="--")
ax.legend(loc="lower right", frameon=False, fontsize=8.5)
ax.text(49, 87, "90% of strong fits", ha="right", fontsize=8.5, color=TEXT2)
ax.set_xlim(0, 50)
ax.set_ylim(0, 102)
ax.set_xlabel("% of resumes read, top-down by score")
ax.set_ylabel("% of strong-fit candidates found")
ax.grid(True, color="#f0f0f0")
finish(fig, ax, "How much reading a recruiter saves", "Average over 12 JDs; steeper = fewer resumes to read",
       "02_review_effort.png")

# 3. feature importance (logistic regression coefficients, standardised)
names = {"in_band": "Experience within JD band", "opt_cov": "Nice-to-have skill coverage",
         "mand_cov": "Mandatory skill coverage", "flag_cov": "JD-relevant exposure flags",
         "tfidf_sim": "TF-IDF similarity to JD", "emb_sim": "Embedding similarity to JD",
         "seniority_fit": "Seniority fit (soft)", "years_x_junior": "Years x junior JD",
         "years_x_senior": "Years x senior JD", "years_experience": "Years of experience",
         "lead_x_senior": "Leadership x senior JD", "mgmt_x_junior": "Mgmt flag x junior JD",
         "years_gap": "Years outside band (signed)", "jd_is_senior": "JD is senior",
         "jd_is_junior": "JD is junior", "mand_all": "Has all mandatory skills",
         "ml_experience_flag": "ML experience flag", "delivery_score": "Delivery exposure score",
         "leadership_score": "Leadership score"}
top = imp.sort_values("lgbm_gain_share", ascending=False).head(10).iloc[::-1]
fig, ax = plt.subplots(figsize=(7.6, 4.4))
ax.barh(range(len(top)), top.lgbm_gain_share * 100, color=BLUE, height=0.6)
for i, v in enumerate(top.lgbm_gain_share * 100):
    ax.text(v + 0.5, i, f"{v:.0f}%", va="center", fontsize=8.5, color=TEXT)
ax.set_yticks(range(len(top)), [names.get(f, f.replace("_", " ")) for f in top.feature])
ax.set_xlim(0, top.lgbm_gain_share.max() * 118)
ax.set_xlabel("Share of total split gain (%)")
finish(fig, ax, "What drives the fit score", "Top 10 features of the final LightGBM model",
       "03_fit_drivers.png")

# 4. data quality: skill typos by skill
raw = [t.strip() for x in df.technical_skills_raw for t in x.split(",")]
import sys; sys.path.insert(0, str(ROOT / "src"))
from skills import canon_of  # noqa: E402
rows = pd.DataFrame({"raw": raw, "canon": [canon_of(t) for t in raw]})
rows["typo"] = rows.raw.str.lower().str.replace(" ", "") != rows.canon.str.lower().str.replace(" ", "")
rate = rows.groupby("canon").typo.mean().sort_values().tail(12) * 100
fig, ax = plt.subplots(figsize=(7.6, 4.4))
ax.barh(range(len(rate)), rate.values, color=BLUE, height=0.6)
for i, v in enumerate(rate.values):
    ax.text(v + 0.3, i, f"{v:.0f}%", va="center", fontsize=8.5, color=TEXT)
ax.set_yticks(range(len(rate)), rate.index)
ax.set_xlabel("% of mentions misspelled")
ax.set_xlim(0, rate.max() * 1.2)
finish(fig, ax, "Skill typos a keyword ATS would miss",
       "1,076 of 20,000 mentions misspelled (1 in 5 resumes); all fixed by fuzzy matching",
       "04_skill_typos.png")

# 5. tiers
tiers = pd.read_csv(OUT / "tier_summary.csv", index_col=0).loc[["Shortlist", "Review", "Reject"]]
fig, ax = plt.subplots(figsize=(7.8, 3.3))
left = 0
for name, color in zip(tiers.index, [BLUE, YELLOW, GREY]):
    w = tiers.loc[name, "share_of_pool"] * 100
    ax.barh(-0.05, w, left=left, color=color, height=0.5, edgecolor="white", linewidth=2)
    lab = (f"{name}: {w:.1f}% of pool, {tiers.loc[name, 'precision'] * 100:.1f}% are strong fits, "
           f"holds {tiers.loc[name, 'share_of_all_strong'] * 100:.0f}% of all strong fits")
    ax.text(0, 1.25 - 0.32 * list(tiers.index).index(name), "\u25A0 ", color=color, fontsize=11, va="center")
    ax.text(2.2, 1.25 - 0.32 * list(tiers.index).index(name), lab, fontsize=8.8, color=TEXT, va="center")
    left += w
ax.set_xlim(0, 100)
ax.set_ylim(-0.35, 1.45)
ax.set_yticks([])
ax.set_xlabel("% of all JD x candidate pairs (60,000)")
finish(fig, ax, "Recommended action per candidate",
       f"Auto-reject removes {tiers.loc['Reject','share_of_pool']*100:.0f}% of the pool "
       f"while losing {tiers.loc['Reject','share_of_all_strong']*100:.0f}% of strong fits", "05_tiers.png")
print("charts written:", sorted(p.name for p in CH.iterdir()))
