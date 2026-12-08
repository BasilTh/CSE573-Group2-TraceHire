"""Text2SQL over our job data: the LLM writes one SQLite query, we run it read-only.

    python CODE/text2sql.py "How many postings ask for Python?"

The tables come from the slice CSVs and the skills file (DATA/cache/jobs.sqlite, rebuilt
when missing). The agent shows the query and its result, so the person can check both.
SQLite stands in for the PostgreSQL the proposal named: the data fits in one small file.
"""
import re
import sqlite3
import sys

import pandas as pd

import pipeline

DB = pipeline.SLICE.parent / "cache" / "jobs.sqlite"
MAX_ROWS = 30
SCHEMA = """Tables (SQLite):
postings(job_id TEXT, title TEXT, company_id TEXT, company_name TEXT, location TEXT, state TEXT,
         experience_level TEXT, salary REAL, views INTEGER, applies INTEGER)
  Note: 2,000 IT and engineering job postings from LinkedIn, spring 2024. state is the two letter US
  Note: state code or NULL. salary is the yearly pay in US dollars, NULL when the posting lists none.
  Note: experience_level is one of: Internship, Entry level, Associate, Mid-Senior level, Director, Executive.
companies(company_id TEXT, name TEXT, company_size TEXT, city TEXT, state TEXT, country TEXT)
job_skills(job_id TEXT, skill TEXT)
  Note: one row per skill a posting asks for. Skill names vary ("Python", "Structured query language SQL",
  Note: "Amazon Web Services AWS software"), so match them with lower(skill) LIKE '%sql%'.
Besides SQLite's own functions, median(x) is available."""
RULES = """Write ONE SQLite SELECT query that answers the question from these tables.
Reply with the SQL only, no explanation and no code fences. Count postings with COUNT(DISTINCT job_id).
Write a single read query only."""
# Do not name write statements in the prompt: ASU's web firewall refuses requests that look
# like SQL injection (403), such as SQL comment marks or write statements. run() enforces read-only anyway.


def build():
    DB.parent.mkdir(parents=True, exist_ok=True)
    jobs = pd.DataFrame(pipeline.read("postings.csv"))
    jobs["state"] = jobs["location"].str.extract(r",\s*([A-Z]{2})$")[0]
    jobs = jobs.rename(columns={"formatted_experience_level": "experience_level", "normalized_salary": "salary"})
    for c in ("salary", "views", "applies"):
        jobs[c] = pd.to_numeric(jobs[c], errors="coerce")
    skills = pd.DataFrame([{"job_id": j, "skill": s} for j, wanted in pipeline.job_skills().items() for s in sorted(wanted)])
    with sqlite3.connect(DB) as con:
        jobs[["job_id", "title", "company_id", "company_name", "location", "state", "experience_level",
              "salary", "views", "applies"]].to_sql("postings", con, if_exists="replace", index=False)
        pd.DataFrame(pipeline.read("companies.csv")).drop(columns=["description", "url"]).to_sql(
            "companies", con, if_exists="replace", index=False)
        skills.to_sql("job_skills", con, if_exists="replace", index=False)


class Median:
    def __init__(self):
        self.values = []

    def step(self, x):
        if x is not None:
            self.values.append(x)

    def finalize(self):
        v = sorted(self.values)
        return None if not v else (v[len(v) // 2] + v[(len(v) - 1) // 2]) / 2


def run(sql):
    """Runs one SELECT on a read-only connection. Returns (columns, rows)."""
    sql = sql.strip().rstrip(";").strip()
    if not re.match(r"(?is)^(select|with)\b", sql):
        raise ValueError("only one SELECT query is allowed")
    if not DB.exists():
        build()
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    con.create_aggregate("median", 1, Median)
    try:
        cur = con.execute(sql)  # SQLite refuses a second statement, and a ";" inside quotes is fine
        return [d[0] for d in cur.description], cur.fetchmany(MAX_ROWS)
    except sqlite3.ProgrammingError as e:
        raise ValueError("only one SELECT query is allowed") from e
    finally:
        con.close()


def clean(reply):
    """The SQL in an LLM reply, without code fences or a leading label."""
    reply = re.sub(r"```(?:sql)?", "", reply, flags=re.I).strip()
    return re.sub(r"(?i)^sql:\s*", "", reply)


def ask(question, write):
    """write(system, user) -> text is the LLM. Returns (sql, columns, rows). A query that
    fails is sent back once with its error."""
    sql = clean(write(f"{RULES}\n\n{SCHEMA}", question))
    try:
        return (sql, *run(sql))
    except (sqlite3.Error, ValueError) as e:
        sql = clean(write(f"{RULES}\n\n{SCHEMA}", f"{question}\n\nThis query failed with {e}:\n{sql}\nWrite a fixed query."))
        return (sql, *run(sql))


def as_text(columns, rows):
    if not rows:
        return "no rows"
    return "; ".join(", ".join(f"{c}={v}" for c, v in zip(columns, r)) for r in rows)


if __name__ == "__main__":
    build()
    cols, rows = run("SELECT COUNT(*) AS n FROM postings")
    assert rows == [(2000,)], rows
    assert run("SELECT COUNT(*) FROM postings WHERE title LIKE '%;%'")[1][0][0] >= 0
    assert run("SELECT median(x) FROM (SELECT 1 AS x UNION ALL SELECT 4 UNION ALL SELECT 10)")[1] == [(4,)]
    for bad in ("DELETE FROM postings", "SELECT 1; DROP TABLE postings"):
        try:
            run(bad)
            raise AssertionError(bad)
        except ValueError:
            pass
    if len(sys.argv) > 1:
        import agents
        sql, cols, rows = ask(sys.argv[1], agents.ask)
        print(sql, "\n", as_text(cols, rows))
    else:
        print("checks passed:", DB)
