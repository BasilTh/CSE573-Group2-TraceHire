"""Support precision: does the quoted span really show the skill? (E1, the presentation's "support" target of 0.95)

The quote check keeps a skill only when its quoted words are in the sentence. That proves the
words are there, not that they mean the skill ("Excel" in "excel at teamwork"). A checker reads
a random sample of kept skills, each with its sentence and quoted span, and marks 1 (the span
shows the skill) or 0. The marks in results.md were made by an LLM;
CHECKER below is what the results file says about them, so change it if someone else does the check.

    python CODE/run_support.py make            # writes EVALUATIONS/support/sample.csv and ~/Downloads/support_check.xlsx
    python CODE/run_support.py score FILE      # FILE: the filled .xlsx or .csv; writes EVALUATIONS/support/results.md
    python CODE/run_support.py recheck         # writes ~/Downloads/support_recheck.xlsx
    python CODE/run_support.py score FILE      # with the filled recheck file: adds the second table

Recheck: the sample shows the stored O*NET name ("Troubleshooting software" for the quote
"troubleshooting"), but the page shows pipeline.shown_name ("Troubleshooting"). The recheck file
holds only the rows where the two differ, under the shown name, for the same checker to mark again.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import pipeline

OUT = pipeline.SLICE.parent.parent / "EVALUATIONS" / "support"
N, SEED = 100, 573
CHECKER = "an LLM (a general chat model, not the model TraceHire runs on)"


def make():
    rows = pd.DataFrame(pipeline.skill_rows("skills_llm.csv"))
    sample = pd.concat([rows[rows.doc_type == t].sample(N // 2, random_state=SEED) for t in ("resume", "job")])
    sample = sample.sample(frac=1, random_state=SEED)[["doc_type", "doc_id", "sent_id", "skill", "span", "sentence"]]
    sample.insert(0, "row", range(1, len(sample) + 1))
    sample["supported"] = ""
    OUT.mkdir(parents=True, exist_ok=True)
    sample.to_csv(OUT / "sample.csv", index=False)
    xlsx = Path.home() / "Downloads" / "support_check.xlsx"
    sample[["row", "skill", "span", "sentence", "supported"]].to_excel(xlsx, index=False)
    print(f"wrote {len(sample)} rows to {OUT / 'sample.csv'} and {xlsx}")


def renamed(sample):
    """The sample rows whose shown name differs from the stored one."""
    return sample[sample.skill.map(pipeline.shown_name) != sample.skill]


def recheck():
    part = renamed(pd.read_csv(OUT / "sample.csv", dtype=str)).copy()
    part["skill"], part["supported"] = part.skill.map(pipeline.shown_name), ""
    xlsx = Path.home() / "Downloads" / "support_recheck.xlsx"
    part[["row", "skill", "span", "sentence", "supported"]].to_excel(xlsx, index=False)
    print(f"wrote {len(part)} rows to {xlsx}")


def table(sample, column):
    rng = np.random.default_rng(SEED)
    lines = ["| Documents | Supported (95% CI) |", "|---|---|"]
    for name, part in (("all", sample), ("resume", sample[sample.doc_type == "resume"]), ("job", sample[sample.doc_type == "job"])):
        v = part[column].astype(int).values
        means = [rng.choice(v, len(v)).mean() for _ in range(2000)]
        lines.append(f"| {name} | {v.mean():.2f} ({np.percentile(means, 2.5):.2f} to {np.percentile(means, 97.5):.2f}) |")
    return lines


def score(file):
    filled = pd.read_excel(file) if str(file).endswith(".xlsx") else pd.read_csv(file)
    sample = pd.read_csv(OUT / "sample.csv", dtype=str)
    marks = filled.set_index("row")["supported"]
    if marks.isna().any() or not marks.astype(int).isin([0, 1]).all():
        sys.exit("every row needs a 1 or a 0 in the supported column")
    rows = sample.row.astype(int)
    if len(marks) == len(sample):        # the full check, under the stored names
        sample["supported"] = rows.map(marks).astype(int)
    elif set(marks.index) == set(renamed(sample).row.astype(int)):   # the recheck, under the shown names
        sample["supported_shown"] = rows.map(marks).fillna(sample.supported.astype(int)).astype(int)
    else:
        sys.exit("the file must hold every sample row, or exactly the rows of the recheck file")
    sample.to_csv(OUT / "sample.csv", index=False)
    lines = ["# Support precision: does the quoted span show the skill?", "",
             f"{len(sample)} kept skills from `skills_llm.csv`, {N // 2} from resumes and {N // 2} from postings, "
             f"sampled at random and marked by {CHECKER}. Target from the presentation: 0.95.", ""] + table(sample, "supported")
    bad = sample[sample.supported.astype(int) == 0]
    lines += ["", f"Not supported ({len(bad)}):", ""] + [f'* {r.skill}: "{r.span}"' for r in bad.itertuples()]
    if "supported_shown" in sample and sample.supported_shown.notna().all():
        n = len(renamed(sample))
        bad = sample[sample.supported_shown.astype(int) == 0]
        lines += ["", "## With the names the page shows", "",
                  f"{n} of the {len(sample)} rows carry a stored O*NET name that the page shows differently "
                  '("Troubleshooting software" is shown as "Troubleshooting"). The same checker marked those rows '
                  "again under the shown name; the other rows keep their mark.", ""] + table(sample, "supported_shown")
        lines += ["", f"Not supported ({len(bad)}):", ""] + [f'* {pipeline.shown_name(r.skill)}: "{r.span}"' for r in bad.itertuples()]
    (OUT / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    {"make": make, "recheck": recheck}[sys.argv[1]]() if sys.argv[1] != "score" else score(sys.argv[2])
