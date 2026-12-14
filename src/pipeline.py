"""Resume Screening & Role Matching using NLP - end-to-end pipeline.

Steps
  1. Validate and clean the parsed resume data (typos, missing values, inconsistencies)
  2. Feature engineering (normalised skills, seniority buckets, leadership / delivery scores ...)
  3. Score every candidate against 12 job descriptions with 9 methods:
       keyword match (ATS baseline), TF-IDF on raw text, TF-IDF on cleaned text,
       word-embedding similarity, rule-based score (with and without skill cleaning), hybrid (rules + NLP),
       logistic regression and LightGBM fit models (leave-one-JD-out CV)
  4. Evaluate rankings (NDCG@50, Precision@50, MAP, review effort) and explain scores
  5. Export cleaned data, ranked shortlists with plain-English reasons, charts

Run:  python src/pipeline.py      (from the project root)
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ndcg_score, average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from job_descriptions import JDS  # noqa: E402

DATA = ROOT / "data"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
RNG = 42

# ---- 1. load + validate
df = pd.read_csv(DATA / "parsed_resumes.csv")
report = {"rows": len(df), "columns": df.shape[1]}

from skills import CANON, normalise_skill  # noqa: E402

raw_tokens = [t.strip() for x in df.technical_skills_raw for t in x.split(",")]
mapped = [normalise_skill(t) for t in raw_tokens]
report["skill_tokens"] = len(raw_tokens)
report["skill_tokens_with_typo"] = int(sum(m[1] for m in mapped))
report["skill_tokens_unmapped"] = int(sum(m[0] is None for m in mapped))
report["unique_raw_skill_spellings"] = len(set(raw_tokens))
report["canonical_skills"] = len(CANON)

df["skills"] = df.technical_skills_raw.apply(
    lambda x: sorted({normalise_skill(t)[0] for t in x.split(",") if normalise_skill(t)[0]}))
df["skill_typo_count"] = df.technical_skills_raw.apply(lambda x: sum(normalise_skill(t)[1] for t in x.split(",")))
report["resumes_with_skill_typo"] = int((df.skill_typo_count > 0).sum())
df["n_skills"] = df.skills.str.len()
report["resumes_with_duplicate_skill_after_cleaning"] = int((df.n_skills < 4).sum())

# keyword-match baseline sees only exact (case-insensitive) spellings, like a basic ATS
df["skills_exact"] = df.technical_skills_raw.apply(
    lambda x: {t.strip().lower() for t in x.split(",")})

# tools / soft skills: same items in different order -> sort to one representation
df["tools"] = df.tools_platforms_raw.apply(lambda x: sorted(t.strip() for t in x.split(",")))
df["soft_skills"] = df.soft_skills_raw.apply(lambda x: sorted(t.strip() for t in x.split(",")))
report["tool_combos_raw_vs_clean"] = [df.tools_platforms_raw.nunique(), df.tools.astype(str).nunique()]

# missing values
report["missing_highest_education"] = int(df.highest_education.isna().sum())
report["missing_education_field"] = int(df.education_field.isna().sum())
df["highest_education"] = df.highest_education.fillna("Unknown")
df["education_field"] = df.education_field.fillna("Unknown")

# logical inconsistencies
df["flag_llm_non_law"] = ((df.highest_education == "LLM") & (df.education_field != "Law")
                          & (df.education_field != "Unknown")).astype(int)
report["llm_degree_with_non_law_field"] = int(df.flag_llm_non_law.sum())
yrs_in_summary = df.experience_summary.str.extract(r"(\d+)")[0].astype(int)
report["summary_years_mismatch"] = int((yrs_in_summary != df.years_experience).sum())
senior_title = df.primary_role.str.contains("Senior|Manager|Consultant")
junior_title = df.primary_role.str.contains("Junior|Executive|Associate|Coordinator")
report["senior_title_under_6yrs"] = int((senior_title & (df.years_experience < 6)).sum())
report["junior_title_over_4yrs"] = int((junior_title & (df.years_experience > 4)).sum())
report["mgmt_flag_on_junior_titles"] = int((junior_title & (df.management_experience_flag == 1)).sum())
report["exact_duplicate_profiles"] = int(df.duplicated(
    subset=[c for c in df.columns if c not in ("candidate_id", "resume_file_name", "candidate_name")
            and df[c].map(type).ne(list).all() and df[c].map(type).ne(set).all()]).sum())
report["keyword_stuffing_suspects_density_ge_0.85"] = int((df.keyword_density_score >= 0.85).sum())
report["resume_length_words_range"] = [int(df.resume_length_words.min()), int(df.resume_length_words.max())]
report["profile_completeness_range"] = [float(df.profile_completeness_score.min()),
                                        float(df.profile_completeness_score.max())]

# ---- 2. feature engineering
FLAGS = [c for c in df.columns if c.endswith("_flag") and c != "flag_llm_non_law"]
df["exp_bucket"] = pd.cut(df.years_experience, [0, 2, 5, 9, 40],
                          labels=["0-2 (entry)", "3-5 (mid)", "6-9 (senior)", "10+ (lead)"])
df["leadership_score"] = df[["management_experience_flag", "people_management_flag",
                             "mentoring_experience_flag", "delivery_lead_experience_flag"]].mean(axis=1)
df["delivery_score"] = df[["project_management_experience_flag", "agile_scrum_experience_flag",
                           "offshore_onsite_model_experience_flag", "multi_vendor_coordination_flag",
                           "delivery_lead_experience_flag"]].mean(axis=1)
df["edu_level"] = df.highest_education.map({"Bachelors": 1, "Masters": 2, "MBA": 2, "LLM": 2, "Unknown": 0})
df["tier_score"] = df.institution_tier.map({"Tier-1": 3, "Tier-2": 2, "Tier-3": 1})
df["achievement_pct"] = df.key_achievements.str.extract(r"(\d+)%")[0].astype(float).fillna(0)
df["quality_score"] = (0.6 * df.profile_completeness_score
                       + 0.4 * (1 - (df.keyword_density_score - 0.6).abs() / 0.6)).round(3)

# candidate text for NLP. role, domain, file name, candidate name are deliberately EXCLUDED
# (they would leak the answer / are not content a JD can be matched against)
df["text_clean"] = (df.skills.str.join(", ") + ". Tools: " + df.tools.str.join(", ") + ". "
                    + df.soft_skills.str.join(", ") + ". " + df.experience_summary + " "
                    + df.project_summary + " " + df.key_achievements + " Education: "
                    + df.education_field + ".")
df["text_raw"] = (df.technical_skills_raw + ". Tools: " + df.tools_platforms_raw + ". " + df.soft_skills_raw
                  + ". " + df.experience_summary + " " + df.project_summary + " " + df.key_achievements)

# ---- ground truth (evaluation only)
LEVEL_OF_ROLE = {r: ("junior" if re.search("Junior|Executive|Associate|Coordinator", r)
                     else "senior" if re.search("Senior|Manager|Consultant", r) else "mid")
                 for r in df.primary_role.unique()}
df["gt_level"] = df.primary_role.map(LEVEL_OF_ROLE)


def relevance(jd):
    same_dom = df.primary_domain.eq(jd["domain"])
    return np.where(same_dom & df.gt_level.eq(jd["level"]), 2, np.where(same_dom, 1, 0))


# ---- 3. scoring
tfidf_clean = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english", min_df=2)
tfidf_raw = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english", min_df=2)
jd_texts = [j["text"] for j in JDS]
Xc = tfidf_clean.fit_transform(list(df.text_clean) + jd_texts)
Xr = tfidf_raw.fit_transform(list(df.text_raw) + jd_texts)
n = len(df)
sim_tfidf_clean = (Xc[:n] @ Xc[n:].T).toarray()
sim_tfidf_raw = (Xr[:n] @ Xr[n:].T).toarray()

import spacy  # noqa: E402

nlp = spacy.load("en_core_web_md", exclude=["tagger", "parser", "ner", "lemmatizer",
                                            "attribute_ruler", "senter"])


def embed(texts):
    v = np.vstack([d.vector for d in nlp.pipe(texts, batch_size=256)])
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)


E = embed(list(df.text_clean))
EJ = embed(jd_texts)
sim_emb = E @ EJ.T


def minmax(x):
    return (x - x.min()) / (x.max() - x.min() + 1e-9)


rows = []
for j, jd in enumerate(JDS):
    mand, opt = set(jd["mandatory"]), set(jd["optional"])
    sk = df.skills.apply(set)
    mand_hit = sk.apply(lambda s: len(s & mand))
    opt_hit = sk.apply(lambda s: len(s & opt))
    lo, hi = jd["years"]
    gap = np.where(df.years_experience < lo, df.years_experience - lo,
                   np.where(df.years_experience > hi, df.years_experience - hi, 0))
    seniority = np.clip(1 - np.abs(gap) / 4, 0, 1)
    flag_cov = df[jd["flags"]].mean(axis=1)
    jd_kw = {s.lower() for s in mand | opt}
    kw = df.skills_exact.apply(lambda s: len(s & jd_kw))
    part = pd.DataFrame({
        "jd_id": jd["id"], "jd_title": jd["title"], "jd_level": jd["level"],
        "candidate_id": df.candidate_id,
        "rel": relevance(jd),
        "keyword_score": kw / len(jd_kw),
        "tfidf_raw_sim": sim_tfidf_raw[:, j],
        "tfidf_sim": sim_tfidf_clean[:, j],
        "emb_sim": sim_emb[:, j],
        "mand_cov": mand_hit / len(mand),
        "opt_cov": opt_hit / len(opt),
        "mand_all": (mand_hit == len(mand)).astype(int),
        "years_gap": gap, "in_band": (gap == 0).astype(int), "seniority_fit": seniority,
        "flag_cov": flag_cov,
        "jd_is_senior": int(jd["level"] == "senior"), "jd_is_junior": int(jd["level"] == "junior"),
    })
    exact_mand = df.skills_exact.apply(lambda s: len(s & {m.lower() for m in mand}))
    exact_opt = df.skills_exact.apply(lambda s: len(s & {o.lower() for o in opt}))
    part["rule_score_no_cleaning"] = (0.45 * exact_mand / len(mand) + 0.15 * exact_opt / len(opt)
                                      + 0.30 * part.seniority_fit + 0.10 * part.flag_cov)
    part["rule_score"] = (0.45 * part.mand_cov + 0.15 * part.opt_cov
                          + 0.30 * part.seniority_fit + 0.10 * part.flag_cov)
    part["hybrid_score"] = (0.6 * part.rule_score + 0.2 * minmax(part.tfidf_sim.values)
                            + 0.2 * minmax(part.emb_sim.values))
    rows.append(part)
pairs = pd.concat(rows, ignore_index=True)

cand_feats = ["years_experience", "leadership_score", "delivery_score", "edu_level", "tier_score",
              "profile_completeness_score", "keyword_density_score", "quality_score"]
# raw experience flags are NOT model inputs: in this data each flag is fully determined by the
# candidate's domain, so the model would learn "how common is this background in the pool"
# instead of "does this candidate fit this JD". They enter only through the JD-relative flag_cov.
pairs = pairs.merge(df[["candidate_id", "management_experience_flag"] + cand_feats], on="candidate_id", how="left")
# interactions so one model can learn level-specific behaviour across JDs
pairs["years_x_senior"] = pairs.years_experience * pairs.jd_is_senior
pairs["years_x_junior"] = pairs.years_experience * pairs.jd_is_junior
pairs["lead_x_senior"] = pairs.leadership_score * pairs.jd_is_senior
pairs["mgmt_x_junior"] = pairs.management_experience_flag * pairs.jd_is_junior

MODEL_FEATS = ["tfidf_sim", "emb_sim", "mand_cov", "opt_cov", "mand_all", "years_gap", "in_band",
               "seniority_fit", "flag_cov", "jd_is_senior", "jd_is_junior", "years_x_senior",
               "years_x_junior", "lead_x_senior", "mgmt_x_junior"] + cand_feats

# supervised fit model - leave-one-JD-out CV so every score is for a JD the model never saw
pairs["lgbm_score"] = np.nan
pairs["logreg_score"] = np.nan
y_bin = (pairs.rel == 2).astype(int)
for jd in JDS:
    te = pairs.jd_id == jd["id"]
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=RNG,
                           verbose=-1)
    m.fit(pairs.loc[~te, MODEL_FEATS], y_bin[~te])
    pairs.loc[te, "lgbm_score"] = m.predict_proba(pairs.loc[te, MODEL_FEATS])[:, 1]
    sc = StandardScaler().fit(pairs.loc[~te, MODEL_FEATS])
    lr = LogisticRegression(max_iter=2000)
    lr.fit(sc.transform(pairs.loc[~te, MODEL_FEATS]), y_bin[~te])
    pairs.loc[te, "logreg_score"] = lr.predict_proba(sc.transform(pairs.loc[te, MODEL_FEATS]))[:, 1]

# final models on all JDs (for explanation / deployment)
final_lgbm = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50,
                                subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=RNG,
                                verbose=-1).fit(pairs[MODEL_FEATS], y_bin)
sc_all = StandardScaler().fit(pairs[MODEL_FEATS])
final_lr = LogisticRegression(max_iter=2000).fit(sc_all.transform(pairs[MODEL_FEATS]), y_bin)

# ---- 4. evaluation
METHODS = {
    "Keyword match (basic ATS)": "keyword_score",
    "TF-IDF, raw text": "tfidf_raw_sim",
    "TF-IDF, cleaned text": "tfidf_sim",
    "Word embeddings (spaCy)": "emb_sim",
    "Rule-based, no skill cleaning": "rule_score_no_cleaning",
    "Rule-based fit score": "rule_score",
    "Hybrid (rules + NLP)": "hybrid_score",
    "Logistic Regression": "logreg_score",
    "LightGBM fit model": "lgbm_score",
}


def review_effort(rel, score, target=0.9):
    """Share of the pool a recruiter must read (top-down) to find `target` of strong-fit candidates."""
    order = np.argsort(-score, kind="stable")
    hits = np.cumsum(rel[order] == 2)
    need = int(np.ceil(target * hits[-1]))
    return (np.argmax(hits >= need) + 1) / len(rel)


metric_rows = []
rng = np.random.default_rng(RNG)
for jd in JDS:
    g = pairs[pairs.jd_id == jd["id"]]
    rel = g.rel.values
    for name, col in METHODS.items():
        # tiny random jitter breaks ties fairly (keyword scores have many ties)
        s = g[col].values + rng.uniform(0, 1e-6, len(g))
        top = np.argsort(-s)[:50]
        metric_rows.append(dict(
            jd_id=jd["id"], jd_title=jd["title"], method=name,
            ndcg_50=ndcg_score([rel], [s], k=50),
            precision_50=(rel[top] == 2).mean(),
            map_strong=average_precision_score(rel == 2, s),
            auc_strong=roc_auc_score(rel == 2, s),
            review_effort_90=review_effort(rel, s),
            n_strong=int((rel == 2).sum())))
metrics = pd.DataFrame(metric_rows)
summary = (metrics.groupby("method", sort=False)[["ndcg_50", "precision_50", "map_strong", "auc_strong",
                                                   "review_effort_90"]].mean().round(3))
summary = summary.loc[list(METHODS)]
metrics.round(4).to_csv(OUT / "metrics_per_jd.csv", index=False)
summary.to_csv(OUT / "model_comparison.csv")
print(summary.to_string())
print(metrics.pivot(index="jd_title", columns="method", values="ndcg_50").round(3)[list(METHODS)].to_string())

# feature importance
imp = pd.DataFrame({"feature": MODEL_FEATS,
                    "lgbm_gain": final_lgbm.booster_.feature_importance("gain"),
                    "logreg_coef": final_lr.coef_[0]})
imp["lgbm_gain_share"] = imp.lgbm_gain / imp.lgbm_gain.sum()
imp.sort_values("lgbm_gain", ascending=False).round(4).to_csv(OUT / "feature_importance.csv", index=False)

# ---- 5. tiers + explanations
# LightGBM is the final model: best Precision@50, MAP, AUC and review effort in leave-one-JD-out CV
# (Logistic Regression is within 0.01 NDCG and kept as the simple, auditable fallback)
FINAL = "lgbm_score"
pairs["fit_probability"] = pairs[FINAL]
# thresholds (chosen on out-of-fold scores): <0.005 auto-reject (keeps ~96% of strong fits), >=0.7 shortlist
pairs["tier"] = pd.cut(pairs.fit_probability, [-1, 0.005, 0.7, 2], labels=["Reject", "Review", "Shortlist"])
# knockout rule (like ATS screening questions): missing a mandatory skill -> at most "Review"
pairs["tier"] = pairs.tier.astype(str)
pairs.loc[(pairs.tier == "Shortlist") & (pairs.mand_all == 0), "tier"] = "Review"
pairs["tier"] = pd.Categorical(pairs.tier, ["Reject", "Review", "Shortlist"], ordered=True)
tier_stats = (pairs.groupby("tier", observed=True)
              .agg(candidates=("rel", "size"), strong_fit=("rel", lambda r: (r == 2).sum()))
              .assign(share_of_pool=lambda t: t.candidates / t.candidates.sum(),
                      precision=lambda t: t.strong_fit / t.candidates,
                      share_of_all_strong=lambda t: t.strong_fit / t.strong_fit.sum()))
tier_stats.round(4).to_csv(OUT / "tier_summary.csv")
print(tier_stats.round(3).to_string())

FLAG_LABEL = {f: f.replace("_experience_flag", "").replace("_flag", "").replace("_", " ") for f in FLAGS}
cand = df.set_index("candidate_id")


def explain(r, jd):
    c = cand.loc[r.candidate_id]
    s = set(c.skills)
    mand_ok = [k for k in jd["mandatory"] if k in s]
    mand_miss = [k for k in jd["mandatory"] if k not in s]
    opt_ok = [k for k in jd["optional"] if k in s]
    lo, hi = jd["years"]
    yrs = int(c.years_experience)
    yrs_txt = f"{yrs} yrs (wants {lo}-{hi}): " + ("in band" if lo <= yrs <= hi else
                                                  "below band" if yrs < lo else "above band")
    flags = [FLAG_LABEL[f] for f in jd["flags"] if c[f] == 1]
    parts = [f"Mandatory matched: {', '.join(mand_ok) or 'none'}"]
    if mand_miss:
        parts.append(f"Missing: {', '.join(mand_miss)}")
    if opt_ok:
        parts.append(f"Nice-to-have: {', '.join(opt_ok)}")
    parts.append(yrs_txt)
    if flags:
        parts.append(f"Exposure: {', '.join(flags)}")
    return " | ".join(parts)


short = []
for jd in JDS:
    g = pairs[pairs.jd_id == jd["id"]].sort_values(["tier", "fit_probability"], ascending=False).head(25).copy()
    g["rank"] = range(1, len(g) + 1)
    g["why"] = [explain(r, jd) for r in g.itertuples()]
    g = g.merge(df[["candidate_id", "candidate_name", "years_experience", "highest_education",
                    "education_field"]], on="candidate_id", how="left", suffixes=("", "_c"))
    short.append(g[["jd_id", "jd_title", "rank", "candidate_id", "candidate_name", "fit_probability", "tier",
                    "rule_score", "tfidf_sim", "emb_sim", "years_experience", "highest_education",
                    "education_field", "why"]])
short = pd.concat(short, ignore_index=True)
short.round(3).to_csv(OUT / "shortlists_top25_per_jd.csv", index=False)

# full scored file (all JD x candidate pairs) - compact
pairs[["jd_id", "candidate_id", "keyword_score", "tfidf_sim", "emb_sim", "rule_score", "hybrid_score",
       "logreg_score", "lgbm_score", "tier"]].round(4).to_csv(OUT / "all_scores.csv.gz", index=False, compression="gzip")

# cleaned data
clean_cols = [c for c in df.columns if c not in ("skills_exact", "text_raw", "gt_level")]
out = df[clean_cols].copy()
for c in ("skills", "tools", "soft_skills"):
    out[c] = out[c].str.join(", ")
out.to_csv(DATA / "cleaned_resumes.csv", index=False)

report["typo_examples"] = Counter(t for t, m in zip(raw_tokens, mapped) if m[1]).most_common(10)
(OUT / "data_validation_report.json").write_text(json.dumps(report, indent=2, default=str))

# objects for charts
pairs.to_pickle(OUT / "_pairs.pkl")
df.to_pickle(OUT / "_df.pkl")
print(json.dumps(report, indent=1, default=str))
