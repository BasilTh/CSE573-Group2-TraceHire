"""E4: end to end. The same question goes to the plain LLM and to TraceHire.

    python CODE/run_e4.py questions   # writes EVALUATIONS/e4/questions.csv (no LLM calls)
    python CODE/run_e4.py run         # asks both arms, writes answers.csv, blind_sheet.csv, key.csv
    python CODE/run_e4.py copy 1      # writes ~/Downloads/e4_grading_1.xlsx for grader 1 (2 for grader 2)
    python CODE/run_e4.py copy human  # the same for a person, with 20 random questions
    python CODE/run_e4.py merge 1 FILE  # writes the filled copy's "better" column into blind_sheet.csv
    python CODE/run_e4.py score       # scores the filled blind sheet and Text2SQL, writes results.md

Questions: 5 test resumes (not in E2 or the gold set) x 5 kinds (match, advice, resume,
company, fit with a pasted job description), plus 10 questions on our job data
with a hand-written gold SQL query. company and fit use the resume's closest posting.
The first run (Dec 7, 40 questions, with a recruiter message kind the chat no longer has) is
kept in EVALUATIONS/e4/dec7.
The match and advice answers use the day's live postings (CODE/live_jobs.py), so answers.csv
records the day the run was made, and a rerun on another day can give other postings.

Blind sheet: each row shows the question and two answers, A and B, in random order. Citation
codes are taken out of TraceHire's answer so the graders cannot tell which is which by its
look; answers.csv keeps both answers in full. Graders write A, B or tie in their own column
and do not look at key.csv or at each other's column. Graders 1 and 2 are LLM judges (GRADERS
below names them). A person can grade a sample of 20 questions in grader_human,
which measures how often the person and each LLM judge agree.

Also scored without graders: routing accuracy (did the question reach the agent of its kind),
citations kept and removed, and Text2SQL execution accuracy (the generated query's first
column matches the gold query's first column, numbers within 1%).
"""
import random
import sys
import time
from datetime import date

import numpy as np
import pandas as pd

import pipeline

OUT = pipeline.SLICE.parent.parent / "EVALUATIONS" / "e4"
RESUMES = ["83816738", "26746496", "19796840", "22890839", "82246962"]
GRADERS = {"grader_1": "LLM judge 1",
           "grader_2": "LLM judge 2",
           "grader_human": "the human grader"}
HUMAN_SAMPLE = 20
SEED = 573

DATA_QUESTIONS = [
    ("How many postings ask for Python?",
     "SELECT COUNT(DISTINCT job_id) FROM job_skills WHERE lower(skill) LIKE '%python%'"),
    ("How many postings ask for both SQL and Python?",
     "SELECT COUNT(DISTINCT a.job_id) FROM job_skills a JOIN job_skills b ON a.job_id = b.job_id "
     "WHERE lower(a.skill) LIKE '%sql%' AND lower(b.skill) LIKE '%python%'"),
    ("What is the median listed yearly salary of postings that ask for AWS?",
     "SELECT median(salary) FROM postings WHERE job_id IN "
     "(SELECT job_id FROM job_skills WHERE lower(skill) LIKE '%aws%')"),
    ("How many entry level postings are in Texas?",
     "SELECT COUNT(*) FROM postings WHERE experience_level = 'Entry level' AND state = 'TX'"),
    ("Which state has the most postings?",
     "SELECT state FROM postings WHERE state IS NOT NULL GROUP BY state ORDER BY COUNT(*) DESC LIMIT 1"),
    ("Which company has the most postings?",
     "SELECT company_name FROM postings WHERE company_name != '' GROUP BY company_name ORDER BY COUNT(*) DESC LIMIT 1"),
    ("What share of postings list a salary?",
     "SELECT AVG(salary IS NOT NULL) FROM postings"),
    ("Which five skills do postings ask for most?",
     "SELECT skill FROM job_skills GROUP BY skill ORDER BY COUNT(DISTINCT job_id) DESC LIMIT 5"),
    ("What is the average listed yearly salary of Mid-Senior level postings?",
     "SELECT AVG(salary) FROM postings WHERE experience_level = 'Mid-Senior level'"),
    ("How many postings in California list a yearly salary above 150,000 dollars?",
     "SELECT COUNT(*) FROM postings WHERE state = 'CA' AND salary > 150000"),
]


def resume_text(rid):
    return next(r["text"] for r in pipeline.read("resumes.csv") if r["resume_id"] == rid)


def resume_rows(rid):
    return [r for r in pipeline.read(pipeline.SKILLS_FILE) if r["doc_id"] == rid]


def make_questions():
    jobs = {j["job_id"]: j for j in pipeline.read("postings.csv")}
    out = []
    for rid in RESUMES:
        have = {r["skill"] for r in pipeline.same_names(resume_rows(rid))}
        top = jobs[pipeline.match_jobs(have, k=1)[0]["job_id"]]
        role, company = top["title"], top["company_name"]
        for kind, q in [("match", "Which jobs fit me best?"),
                        ("advice", "What skills should I learn next?"),
                        ("resume", "How can I make my resume stronger?"),
                        ("company", f"What can you tell me about {company} as an employer?"),
                        ("fit", f"Am I a good fit for this job?\n\n{role} at {company}\n\n{top['description']}")]:
            out.append({"question_id": f"{rid}-{kind}", "resume_id": rid, "kind": kind, "question": q, "gold_sql": ""})
    for i, (q, sql) in enumerate(DATA_QUESTIONS, 1):
        out.append({"question_id": f"data-{i:02d}", "resume_id": RESUMES[0], "kind": "data", "question": q, "gold_sql": sql})
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).to_csv(OUT / "questions.csv", index=False)
    print(f"wrote {len(out)} questions")


def readable(text):
    """TraceHire's answer without citation codes, as the page shows it and the blind graders see it."""
    import agents
    return agents.shown(text).strip()


def run():
    import agents
    import live_jobs
    import text2sql
    qs = pd.read_csv(OUT / "questions.csv", dtype=str).fillna("")
    # Read each resume's live postings first, as the page does in the background while a person
    # reads, so no answer runs out of time waiting for the LLM to read a posting.
    for rid in qs.resume_id.unique():
        have = {r["skill"] for r in pipeline.same_names(resume_rows(rid))}
        jobs = live_jobs.read_skills(live_jobs.candidates(have, agents.role_types(frozenset(have)), 10), seconds=900)
        print(rid, f"{sum(bool(j['rows']) for j in jobs)} of {len(jobs)} live postings read")
    rows = []
    for q in qs.to_dict("records"):
        text, rrows = resume_text(q["resume_id"]), resume_rows(q["resume_id"])
        t = time.time()
        base = agents.answer_baseline(q["question"], text)
        t_base, t = time.time() - t, time.time()
        state = agents.run(q["question"], text, pipeline.same_names(rrows))
        rows.append({**q, "baseline": base, "tracehire": state["answer"], "tracehire_text": state.get("text", state["answer"]),
                     "route": state["route"], "cited": len(state.get("cited", [])), "dropped": len(state.get("dropped", [])),
                     "live_day": str(date.today()),
                     "seconds_baseline": round(t_base, 1), "seconds_tracehire": round(time.time() - t, 1)})
        print(q["question_id"], state["route"], f"{rows[-1]['seconds_tracehire']} s")
        pd.DataFrame(rows).to_csv(OUT / "answers.csv", index=False)

    sql_rows = []
    for q in qs[qs.kind == "data"].to_dict("records"):
        try:
            sql, cols, got = text2sql.ask(q["question"], agents.ask)
            error = ""
        except Exception as e:
            sql, got, error = "", [], str(e)
        sql_rows.append({"question_id": q["question_id"], "generated_sql": sql, "error": error,
                         "correct": same_answer(got, text2sql.run(q["gold_sql"])[1])})
    pd.DataFrame(sql_rows).to_csv(OUT / "text2sql.csv", index=False)

    rng = random.Random(SEED)
    sheet, key = [], []
    for r in rows:
        pair = [("baseline", r["baseline"]), ("tracehire", readable(r["tracehire_text"]))]
        rng.shuffle(pair)
        sheet.append({"question_id": r["question_id"], "question": r["question"][:600],
                      "answer_A": pair[0][1], "answer_B": pair[1][1], **{g: "" for g in GRADERS}})
        key.append({"question_id": r["question_id"], "A": pair[0][0], "B": pair[1][0]})
    pd.DataFrame(sheet).to_csv(OUT / "blind_sheet.csv", index=False)
    pd.DataFrame(key).to_csv(OUT / "key.csv", index=False)


def same_answer(got, gold):
    """The first column of both results holds the same values (numbers within 1%, or as a percent)."""
    def norm(v):
        return round(float(v), 6) if isinstance(v, (int, float)) else str(v).strip().lower()
    a, b = [norm(r[0]) for r in got], [norm(r[0]) for r in gold]
    if len(a) != len(b):
        return False
    for x, y in zip(sorted(a, key=str), sorted(b, key=str)):
        if isinstance(x, float) and isinstance(y, float):
            if not any(abs(x * s - y) <= 0.01 * max(abs(y), 1e-9) for s in (1, 0.01)):
                return False
        elif x != y:
            return False
    return True


def bootstrap(values):
    rng = np.random.default_rng(SEED)
    means = [rng.choice(values, len(values)).mean() for _ in range(2000)]
    return f"{np.mean(values):.2f} ({np.percentile(means, 2.5):.2f} to {np.percentile(means, 97.5):.2f})"


def score():
    ans = pd.read_csv(OUT / "answers.csv", dtype=str).fillna("")
    sql = pd.read_csv(OUT / "text2sql.csv")
    lines = ["# E4 results: plain LLM versus TraceHire", "",
             f"{len(ans)} questions on {ans.resume_id.nunique()} test resumes, model `{__import__('agents').MODEL}`."]
    if "live_day" in ans:
        lines.append(f"The job and skill answers use live postings from company job boards, read on {ans.live_day.iloc[0]}.")
    lines.append("")
    routed = ans.route == ans.kind
    lines += [f"Routing: {routed.sum()} of {len(ans)} questions reached the agent of their kind.",
              f"Citations: {ans.cited.astype(int).sum()} kept, {ans.dropped.astype(int).sum()} removed as pointing to no source; "
              f"{(ans.cited.astype(int) == 0).sum()} answers cite nothing.",
              f"Median seconds per answer: plain LLM {ans.seconds_baseline.astype(float).median():.1f}, "
              f"TraceHire {ans.seconds_tracehire.astype(float).median():.1f}.",
              f"Median answer length: plain LLM {ans.baseline.str.len().median():.0f} characters, TraceHire "
              f"{ans.tracehire_text.str.len().median():.0f}. A grader may tell the two apart by length alone.",
              f"Text2SQL execution accuracy: {int(sql.correct.sum())} of {len(sql)} queries give the gold query's answer.", ""]
    sheet = pd.read_csv(OUT / "blind_sheet.csv", dtype=str).fillna("")
    key = pd.read_csv(OUT / "key.csv", dtype=str).set_index("question_id")
    kinds = ans.set_index("question_id").kind
    person = (f" A person graded {(sheet.grader_human != '').sum()} of the questions the same way, without seeing the judges' marks."
              if "grader_human" in sheet and (sheet.grader_human != "").any() else "")
    lines += ["Which answer is better was graded by two LLM judges." + person + " Each saw the start of the resume, the "
              "question and the two answers as A and B in random order. The judges are two different general chat models, "
              "and neither is the model TraceHire runs on. LLM judge 2 was also used as a coding tool while we wrote "
              "TraceHire, so it is not a fully independent judge.", ""]
    for g, who in GRADERS.items():
        sheet[g] = sheet[g].str.strip().str.upper() if g in sheet else ""
        votes = sheet[sheet[g].isin(["A", "B", "TIE"])]
        if votes.empty:
            lines.append(f"{who[0].upper() + who[1:]}: no preferences yet.")
            continue
        win = [1.0 if v.upper() != "TIE" and key.loc[q, v.upper()] == "tracehire" else 0.5 if v.upper() == "TIE" else 0.0
               for q, v in zip(votes.question_id, votes[g])]
        lines.append(f"{who[0].upper() + who[1:]}: {len(votes)} of {len(sheet)} judged. TraceHire preferred (tie = half) "
                     f"{bootstrap(np.array(win))} (95% CI).")
        per = pd.Series(win, index=votes.question_id).groupby(kinds.reindex(votes.question_id).values).mean()
        lines += [f"  {k}: {v:.2f}" for k, v in per.items()]
    lines.append("")
    names = list(GRADERS)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            both = sheet[(sheet[a] != "") & (sheet[b] != "")]
            if len(both):
                lines.append(f"{GRADERS[a]} and {GRADERS[b]} gave the same mark on "
                             f"{(both[a] == both[b]).sum()} of {len(both)} questions.")
    (OUT / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def copy(n):
    """An easy-to-fill copy of the blind sheet for one grader, with the start of the resume
    the question is about and without the other grader's column."""
    from pathlib import Path
    sheet = pd.read_csv(OUT / "blind_sheet.csv", dtype=str).fillna("")
    rid = sheet.question_id.str.split("-").str[0]
    sheet["resume"] = [" ".join(resume_text(r).split())[:1500] if r in RESUMES else "(a question about our job data, no resume)"
                       for r in rid]
    sheet["better"] = sheet.get(f"grader_{n}", "")
    if n == "human":
        sheet = sheet.sample(HUMAN_SAMPLE, random_state=SEED).sort_index()
    widths = {"question_id": 16, "resume": 50, "question": 30, "answer_A": 70, "answer_B": 70, "better": 8}
    path = Path.home() / "Downloads" / f"e4_grading_{n}.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as xl:
        sheet[list(widths)].to_excel(xl, index=False, sheet_name="grade")
        ws = xl.sheets["grade"]
        ws.freeze_panes = "A2"
        from openpyxl.styles import Alignment
        from openpyxl.worksheet.datavalidation import DataValidation
        for i, width in enumerate(widths.values(), 1):
            ws.column_dimensions[ws.cell(1, i).column_letter].width = width
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        dv = DataValidation(type="list", formula1='"A,B,tie"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"F2:F{len(sheet) + 1}")
    print(f"wrote {path} with {len(sheet)} rows for grader {n}")


def merge(n, filled):
    got = (pd.read_excel(filled, dtype=str) if str(filled).endswith(".xlsx") else pd.read_csv(filled, dtype=str)).fillna("")
    votes = dict(zip(got.question_id, got.better.str.strip()))
    sheet = pd.read_csv(OUT / "blind_sheet.csv", dtype=str).fillna("")
    bad = [q for q, v in votes.items() if v.upper() not in ("", "A", "B", "TIE")]
    if bad or not set(votes) <= set(sheet.question_id) or (n != "human" and len(votes) != len(sheet)):
        sys.exit(f"Only A, B, tie or empty is allowed, and every question must be in the file "
                 f"(a person's file may hold a sample). Problem rows: {bad}. Nothing changed.")
    sheet[f"grader_{n}"] = [votes.get(q) or old for q, old in zip(sheet.question_id, sheet.get(f"grader_{n}", [""] * len(sheet)))]
    sheet.to_csv(OUT / "blind_sheet.csv", index=False)
    print(f"merged: grader {n} has judged {(sheet[f'grader_{n}'] != '').sum()} of {len(sheet)} questions")


if __name__ == "__main__":
    pipeline.SKILLS_FILE = "skills_llm.csv"
    if sys.argv[1] in ("copy", "merge"):
        assert sys.argv[2] in ("1", "2", "human"), "grader 1, 2 or human"
        copy(sys.argv[2]) if sys.argv[1] == "copy" else merge(sys.argv[2], sys.argv[3])
    else:
        {"questions": make_questions, "run": run, "score": score}[sys.argv[1]]()
