# Resume screening and role matching (NLP)

I built this to see how far a simple keyword ATS is from a proper matching model. It ranks 5,000 parsed resumes against 12 job descriptions, gives every candidate a fit score, puts them in Shortlist / Review / Reject, and writes a short reason for each recommendation.

The data is a synthetic dataset from a course brief (a recruitment firm called TalentBridge). There were no job descriptions and no hiring labels in it, so I wrote the JDs myself and built a proxy label (explained below). Keep that in mind when reading the numbers.

## Results in short

Averaged over the 12 JDs. The ML models were always scored on a JD they did not see in training.

| | Keyword ATS | LightGBM (final) |
|---|---|---|
| Precision@50 | 0.51 | 0.96 |
| NDCG@50 | 0.75 | 0.98 |
| ROC-AUC | 0.91 | 0.98 |
| Resumes to read to find 90% of strong fits | 22.2% | 12.0% |

So a recruiter reads about 46% fewer resumes for the same coverage. The Reject tier removes 83% of the pool and loses 4.4% of strong fits. The Shortlist tier is 86% precise.

## Data

`data/parsed_resumes.csv` has 5,000 resumes and 34 columns (definitions in `data/data_definition.xlsx`): skills, tools, soft skills, short experience / project summaries, years of experience, education, 16 yes/no experience flags (management, cloud, ML, client-facing etc.) and a few ATS fields like keyword density. There are 6 functions (IT, Data Science, HR, Legal, Engineering, Management) and 25 roles.

## Cleaning

The numbers are in `outputs/data_validation_report.json`.

- Misspelled skills were the main problem: 1,076 of 20,000 skill mentions (`Pyhton`, `Jvaa`, `Powe rBI`, `Kuebrnetes`...), spread over 1,006 resumes (20%). There were 212 spellings for 30 real skills. I used RapidFuzz plus a same-letters check, and all of them mapped back correctly.
- Tool lists had the same items in different order (`AWS, Jira` vs `Jira, AWS`), so I sorted them.
- `highest_education` (270) and `education_field` (237) had missing values. I filled them as `Unknown`.
- 1,063 people have an LLM (law master's) in a non-law field. I flagged these instead of dropping them.
- 423 resumes have keyword density of 0.85 or more (keyword stuffing). This goes into a resume quality score.
- Seniority titles and years of experience were consistent, and there were no duplicates. Resumes are very short (48 to 63 words).

![Skill typos](charts/04_skill_typos.png)

## Job descriptions and the label

I wrote 12 JDs in `src/job_descriptions.py` across all six functions and three levels (Data Analyst, ML Engineer, Junior Data Scientist, Senior Software Engineer, Cloud/DevOps, HR Manager, Corporate Lawyer, Senior Project Manager and others). Each has mandatory skills, nice-to-have skills, an experience band and some free text.

Since there are no hiring outcomes, the label is:
- 2 = strong fit: same function and same seniority level as the JD
- 1 = partial fit: same function, different level
- 0 = no fit

The candidate's role, domain, file name and name are used only for this label and never as model inputs, otherwise the model would just read the answer.

## Features

For every candidate x JD pair (60,000 pairs):
- mandatory and nice-to-have skill coverage, and whether all mandatory skills are present
- experience gap to the JD band, in-band flag
- coverage of the experience flags that matter for that JD
- TF-IDF cosine similarity (1-2 grams) between resume text and JD
- word embedding similarity using spaCy `en_core_web_md` vectors
- a few seniority interactions (years x senior JD, leadership x senior JD etc.)

One thing I noticed: each raw experience flag is fully decided by the candidate's domain in this data. If I gave the raw flags to the model it would learn "how common is this background" and not "does this person fit this JD". So they only go in through the JD-relative coverage feature.

## Methods compared

1. Keyword match on exact skill names (basic ATS)
2. TF-IDF on raw text
3. TF-IDF on cleaned text
4. Word embedding similarity
5. Rule-based score without skill cleaning (0.45 mandatory + 0.15 optional + 0.30 seniority + 0.10 flags)
6. Same rule-based score on cleaned skills
7. Hybrid: 0.6 rules + 0.2 TF-IDF + 0.2 embeddings
8. Logistic regression on all pair features
9. LightGBM on all pair features (final)

For validation I used leave-one-JD-out: train on 11 JDs, score the 12th. That is closer to how a new opening would come in.

## Results

| Method | NDCG@50 | P@50 | MAP | ROC-AUC | % read for 90% of strong fits |
|---|---|---|---|---|---|
| Keyword match | 0.752 | 0.508 | 0.492 | 0.914 | 22.2% |
| TF-IDF, raw | 0.737 | 0.482 | 0.479 | 0.901 | 24.5% |
| TF-IDF, cleaned | 0.738 | 0.488 | 0.474 | 0.899 | 24.5% |
| Word embeddings | 0.755 | 0.505 | 0.439 | 0.877 | 32.8% |
| Rules, no cleaning | 0.874 | 0.747 | 0.671 | 0.954 | 19.2% |
| Rules | 0.877 | 0.755 | 0.692 | 0.958 | 19.5% |
| Hybrid | 0.855 | 0.710 | 0.678 | 0.959 | 15.9% |
| Logistic regression | 0.978 | 0.945 | 0.838 | 0.979 | 13.7% |
| LightGBM | 0.977 | 0.958 | 0.863 | 0.983 | 12.0% |

![Model comparison](charts/01_model_comparison.png)

![Review effort](charts/02_review_effort.png)

What I took from this:
- Text similarity finds the right function but can't tell junior from senior. For Senior Software Engineer, Junior Software Engineer and HR Manager, TF-IDF P@50 is only 0.12 to 0.14.
- Adding seniority through rules takes P@50 from 0.51 to 0.76.
- The ML models learn the weights and reach 0.96 on unseen JDs. I picked LightGBM because it was best on P@50, MAP, AUC and review effort. Logistic regression is almost the same (within 0.01 NDCG) and easier to explain, so it's a reasonable fallback.
- Skill cleaning barely changes TF-IDF, because only about 5% of mentions are misspelled and the rest of the text still carries the domain. Where it really matters is the mandatory-skill check: without it, 1 in 5 resumes would fail an exact filter for a skill they do have.
- Weakest JD is Talent Acquisition Specialist (P@50 0.68). Mid and senior HR profiles overlap in years (6-10) and have the same skills.

Per-JD numbers: `outputs/metrics_per_jd.csv`.

### What drives the score

![Fit drivers](charts/03_fit_drivers.png)

Nice-to-have skill coverage, being inside the experience band, and TF-IDF similarity make up about 60% of the model's split gain.

### Tiers

| Tier | Rule | Share of pool | Precision (strong fit) | Share of all strong fits |
|---|---|---|---|---|
| Shortlist | fit >= 0.70 and has every mandatory skill | 2.5% | 86.4% | 23.4% |
| Review | 0.005 <= fit < 0.70, or missing a mandatory skill | 14.5% | 46.3% | 72.2% |
| Reject | fit < 0.005 | 83.0% | 0.5% | 4.4% |

![Tiers](charts/05_tiers.png)

Thresholds were set on out-of-fold scores. If someone scores high but is missing a must-have skill, they go to Review rather than straight to Shortlist, similar to ATS screening questions.

Each ranked candidate gets a reason (`outputs/shortlists_top25_per_jd.csv`), for example:

```
ML Engineer  #1  CND_100864  fit 0.994  Shortlist
Mandatory matched: Python, Machine Learning | Nice-to-have: TensorFlow, NLP | 5 yrs (wants 3-10): in band | Exposure: ml
```

## If this were used for real

- Use the Reject tier: recruiters open only 17% of the pool and still see 96% of strong fits.
- Fix skill spellings before any keyword filter, since 20% of resumes have at least one typo.
- Write JDs with clear mandatory skills and an experience band. Seniority is the second biggest driver and text alone can't recover it.
- Keep a person on the Review tier, especially where levels overlap.
- Log real recruiter decisions and retrain on those instead of my rule-based label.
- Check shortlist rates by institution tier before using it. Education and institution tier together carry under 0.5% of the gain here, so they could be dropped.

## Limitations

- The data is synthetic and templated (around 250 summary templates, very short resumes), so the absolute scores are higher than you'd get on real resumes. The comparison between methods is the useful part.
- The label is a proxy (function + level), not real hiring decisions. Within one function, roles share the same skills (Data Analyst vs ML Engineer), so the data can't separate them.
- Embeddings are static spaCy word vectors. I wanted to try a sentence-transformer model (`all-MiniLM-L6-v2`) but couldn't download it in the environment I used. `embed()` in `src/pipeline.py` is the only function to change if you want to swap it.
- Results depend on how I wrote the 12 JDs.

## Structure

```
data/      parsed_resumes.csv (input), data_definition.xlsx, cleaned_resumes.csv
src/       skills.py (skill list + typo fix), job_descriptions.py, pipeline.py, charts.py
outputs/   model comparison, per-JD metrics, shortlists with reasons, tiers, all scores
charts/    the charts above
```

## Run it

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_md
python src/pipeline.py   # about a minute
python src/charts.py
```

Python, pandas, scikit-learn, LightGBM, spaCy, RapidFuzz, matplotlib.
