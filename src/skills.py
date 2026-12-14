"""Skill vocabulary and typo-tolerant normaliser."""
from rapidfuzz import fuzz, process

CANON = ["SQL", "Python", "AWS", "Git", "Docker", "Linux", "Kubernetes", "Java", "NLP", "TensorFlow",
         "Power BI", "Pandas", "Machine Learning", "HRMS", "Recruitment", "HR Analytics",
         "Contract Drafting", "Legal Research", "Due Diligence", "Compliance", "Employee Engagement",
         "Payroll", "CAD", "Manufacturing", "SolidWorks", "Quality Control", "Risk Management",
         "Stakeholder Management", "Strategy", "Agile"]
CANON_KEY = {c.lower().replace(" ", ""): c for c in CANON}


def normalise_skill(tok: str):
    """Map a noisy skill token (e.g. 'Pyhton', 'Powe rBI') to its canonical name."""
    key = tok.strip().lower().replace(" ", "")
    if key in CANON_KEY:
        return CANON_KEY[key], False
    best, score, _ = process.extractOne(key, list(CANON_KEY), scorer=fuzz.ratio)
    # typos in this data are letter swaps -> same multiset of letters; use as a safety check
    if score >= 70 and sorted(best) == sorted(key):
        return CANON_KEY[best], True
    if score >= 80:
        return CANON_KEY[best], True
    return None, True


def canon_of(tok: str):
    return normalise_skill(tok)[0]
