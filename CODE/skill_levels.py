"""How hard each skill is, estimated from our resumes with a Rasch model.

    python CODE/skill_levels.py      # writes DATA/slice/skill_levels.csv and EVALUATIONS/skill_levels/results.md

The Rasch model says resume p mentions skill s with probability sigmoid(theta_p - b_s).
theta_p is how much the resume shows in general, b_s is how rarely the skill is
mentioned once that is taken into account. A high b is a skill few resumes reach.
This is a provisional corpus proxy for difficulty, not a measure of how hard a skill is
to learn: a rare skill can also be new, niche or simply not written down.

Only skills that at least MIN_RESUMES resumes mention get a level; the rest are
"unplaced", never "easy". The levels are split into thirds: lower, middle and higher
endorsement tier, shown on the page as Easy, Medium and Hard (provisional).
Uncertainty: a bootstrap over resumes gives a standard error for each b.
Baseline: the plain frequency score, -logit(share of resumes that mention the skill).
"""
import csv
from collections import defaultdict
from functools import cache
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr

import pipeline

MIN_RESUMES = 5
L2 = 0.1           # keeps theta and b finite for resumes and skills at the edges
BOOTSTRAP = 50
TIERS = ("Easy", "Medium", "Hard")
FILE = pipeline.SLICE / "skill_levels.csv"
OUT = Path(__file__).parent.parent / "EVALUATIONS" / "skill_levels"


def resume_matrix(rows):
    """0/1 matrix resumes x skills (1 = the resume mentions it), for skills with enough resumes."""
    has = defaultdict(set)
    for r in rows:
        if r["doc_type"] == "resume":
            has[r["skill"]].add(r["doc_id"])
    skills = sorted(s for s, docs in has.items() if len(docs) >= MIN_RESUMES)
    resumes = sorted({d for s in skills for d in has[s]} | {r["doc_id"] for r in rows if r["doc_type"] == "resume"})
    index = {d: i for i, d in enumerate(resumes)}
    x = np.zeros((len(resumes), len(skills)))
    for j, s in enumerate(skills):
        x[[index[d] for d in has[s]], j] = 1
    return x, skills


def fit_rasch(x):
    """Regularized joint maximum likelihood. Returns b, centred to mean 0."""
    n, m = x.shape

    def loss(v):
        theta, b = v[:n], v[n:]
        z = theta[:, None] - b[None, :]
        p = 1 / (1 + np.exp(-z))
        nll = np.sum(np.logaddexp(0, z) - x * z) + L2 / 2 * (theta @ theta + b @ b)
        resid = x - p
        return nll, np.concatenate([-resid.sum(1) + L2 * theta, resid.sum(0) + L2 * b])

    v = minimize(loss, np.zeros(n + m), jac=True, method="L-BFGS-B").x
    b = v[n:]
    return b - b.mean()


def levels(rows):
    x, skills = resume_matrix(rows)
    b = fit_rasch(x)
    rng = np.random.default_rng(573)
    boots = [fit_rasch(x[rng.integers(0, len(x), len(x))]) for _ in range(BOOTSTRAP)]
    se = np.std(boots, axis=0)
    cut = np.quantile(b, [1 / 3, 2 / 3])
    share = x.mean(0)
    out = [{"skill": s, "resumes": int(x[:, j].sum()), "b": round(float(b[j]), 3), "se": round(float(se[j]), 3),
            "tier": TIERS[int(np.searchsorted(cut, b[j]))]} for j, s in enumerate(skills)]
    rho = spearmanr(b, -np.log(share / (1 - share))).statistic
    return sorted(out, key=lambda r: r["b"]), rho, x.shape


@cache
def table():
    """skill -> its row in skill_levels.csv (skills that are not in it are unplaced)."""
    return {r["skill"]: {**r, "b": float(r["b"]), "se": float(r["se"])} for r in pipeline.read(FILE.name)}


def main():
    out, rho, (n, m) = levels(pipeline.skill_rows())
    with open(FILE, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    jobs = pipeline.job_skills()
    placed = np.mean([sum(s in {r["skill"] for r in out} for s in v) / len(v) for v in jobs.values()])
    tiers = {t: [r for r in out if r["tier"] == t] for t in TIERS}
    lines = [f"# Skill levels (Rasch, provisional corpus proxy), file {pipeline.SKILLS_FILE}", "",
             f"- {n} resumes, {m} skills mentioned in at least {MIN_RESUMES} resumes get a level; all other skills are unplaced.",
             f"- On average {placed:.0%} of a posting's skills have a level.",
             f"- Standard error of b from {BOOTSTRAP} bootstrap samples of resumes: median {np.median([r['se'] for r in out]):.2f} logits.",
             f"- Spearman correlation with the plain frequency baseline: {rho:.2f}. The Rasch level also allows for how much each resume lists, so the two can disagree for skills that only long resumes name.", ""]
    for t in TIERS:
        lines.append(f"- {t} ({len(tiers[t])} skills), for example: " +
                     ", ".join(f"{r['skill']} ({r['resumes']})" for r in tiers[t][:: max(1, len(tiers[t]) // 8)][:8]))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    # Check on made-up data: a skill everyone has must come out easier than one only the
    # strongest resumes have.
    toy = np.array([[1, 1, 1], [1, 1, 0], [1, 0, 0], [1, 1, 0], [1, 0, 0]], float)
    b = fit_rasch(toy)
    assert b[0] < b[1] < b[2], b
    main()
