"""Role types: which kinds of roles a resume fits, k-means (classical) versus the LLM (agents.role_types).

    k-means  the 2,000 stored posting titles as TF-IDF vectors, grouped into 40 clusters
             (Lloyd's k-means). A cluster is named by its most common title once seniority
             words and anything after a comma, dash or bracket are taken off. A resume's role
             types are the names of the 3 clusters most of its 30 closest postings fall in.
    llm      the LLM names 2 or 3 role types from the titles of the same 30 postings (what the chat uses).

Scored on the 20 E2 resumes with the E2 judgments: among the judged postings whose title has
every word of a role type (pipeline.has_role), the share judged a fit (precision), and the share
of all judged fits that such a title covers (recall). 95% bootstrap intervals over resumes.

    python CODE/run_roles.py     # writes EVALUATIONS/roles/results.md (needs the LLM API for the llm arm)
"""
import re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

import pipeline

OUT = pipeline.SLICE.parent.parent / "EVALUATIONS" / "roles"
E2 = pipeline.SLICE.parent.parent / "EVALUATIONS" / "e2"
CLUSTERS, CLOSEST, SEED = 40, 30, 573
SENIORITY = (r"\b(senior|sr|junior|jr|lead|staff|principal|chief|head|associate|assistant|intern|entry level|"
             r"mid level|part time|full time|contract|temporary|remote|hybrid|i{1,3}|iv|[1-4])\b")


def base_title(title):
    """ "Sr. Data Engineer - Payments (Remote)" -> "data engineer"; "Part-Time Technician" -> "technician" """
    t = re.split(r"\s[-–—/|]\s|[,(:]", title.lower().replace("-", " ", 1) if re.match(r"\w+-\w", title) else title.lower())[0]
    return " ".join(re.sub(SENIORITY, " ", re.sub(r"[^\w\s]", " ", t)).split())


def clusters(jobs):
    """Each stored posting's cluster, and each cluster's name."""
    titles = [base_title(j["title"]) or j["title"].lower() for j in jobs]
    x = TfidfVectorizer().fit_transform(titles)
    label = KMeans(CLUSTERS, n_init=10, random_state=SEED).fit_predict(x)
    names = {c: Counter(t for t, l in zip(titles, label) if l == c).most_common(1)[0][0] for c in set(label)}
    return {j["job_id"]: c for j, c in zip(jobs, label)}, names


def kmeans_roles(have, cluster_of, names, k=3):
    near = [cluster_of[j["job_id"]] for j in pipeline.match_jobs(have, k=CLOSEST)]
    return [names[c] for c, _ in Counter(near).most_common(k)]


def score(roles, judged, title):
    """Precision and recall of the role types over one resume's judged postings ({job_id: 0 or 1})."""
    hit = {j for j in judged if any(pipeline.has_role(title[j], r) for r in roles)}
    fits = {j for j, v in judged.items() if v}
    return (sum(judged[j] for j in hit) / len(hit) if hit else 0.0), (len(hit & fits) / len(fits) if fits else 0.0)


def bootstrap(values, n=2000):
    rng = np.random.default_rng(SEED)
    means = [rng.choice(values, len(values)).mean() for _ in range(n)]
    return f"{np.mean(values):.2f} ({np.percentile(means, 2.5):.2f} to {np.percentile(means, 97.5):.2f})"


if __name__ == "__main__":
    import agents
    pipeline.SKILLS_FILE = "skills_llm.csv"
    jobs = pipeline.read("postings.csv")
    title = {j["job_id"]: j["title"] for j in jobs}
    cluster_of, names = clusters(jobs)
    sheet = pd.read_csv(E2 / "judging_sheet.csv", dtype=str).fillna("")
    sheet = sheet[sheet.judge_llm != ""]
    have = {}
    for r in pipeline.skill_rows():
        have.setdefault(r["doc_id"], set()).add(r["skill"])

    rows = []
    for rid in pd.read_csv(E2 / "resumes.csv", dtype=str).resume_id:
        judged = {j: int(v) for j, v in zip(sheet[sheet.resume_id == rid].job_id, sheet[sheet.resume_id == rid].judge_llm)}
        skills = have.get(rid, set())
        for method, roles in (("k-means", kmeans_roles(skills, cluster_of, names)),
                              ("llm", list(agents.role_types(frozenset(skills))))):
            p, r = score(roles, judged, title)
            rows.append({"resume_id": rid, "method": method, "roles": "; ".join(roles), "precision": p, "recall": r})
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "per_resume.csv", index=False)

    lines = ["# Role types: k-means clusters versus the LLM", "",
             f"{df.resume_id.nunique()} E2 resumes, scored on their judged postings (labels from the E2 LLM judge). k-means: "
             f"{CLUSTERS} clusters of the 2,000 stored posting titles; both methods read the same {CLOSEST} closest postings.", "",
             "| Method | Precision (95% CI) | Recall (95% CI) | Role types per resume |", "|---|---|---|---|"]
    for m, g in df.groupby("method", sort=False):
        lines.append(f"| {m} | {bootstrap(g.precision.values)} | {bootstrap(g.recall.values)} | "
                     f"{g.roles.str.count(';').add(1).mean():.1f} |")
    lines += ["", "Precision: of the judged postings whose title names one of the role types, the share judged a fit. "
              "Recall: of the postings judged a fit, the share whose title names one of the role types.", "",
              "Examples (first 5 resumes):", ""]
    for rid, g in list(df.groupby("resume_id", sort=False))[:5]:
        lines.append(f"* {rid}: k-means {g[g.method == 'k-means'].roles.iloc[0]}; LLM {g[g.method == 'llm'].roles.iloc[0]}")
    (OUT / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    assert base_title("Sr. Data Engineer - Payments (Remote)") == "data engineer"
    assert base_title("Part-Time Technician") == "technician" and base_title("Full Stack Developer, AI") == "full stack developer"
    assert score(["data engineer"], {"a": 1, "b": 0, "c": 1}, {"a": "Data Engineer", "b": "Data Engineer II", "c": "Analyst"}) == (0.5, 0.5)
