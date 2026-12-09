"""The working parts behind the TraceHire page.

Run this file to check the functions and rebuild DATA/slice/skills.csv:

    python CODE/pipeline.py
"""
import os
import re
from collections import Counter
from functools import cache
from pathlib import Path

import pandas as pd

SLICE = Path(__file__).parent.parent / "DATA" / "slice"

# What people write -> the name O*NET uses for it.
SHORT_FORMS = {
    "SQL": "Structured query language SQL", "AWS": "Amazon Web Services AWS software",
    "HTML": "Hypertext markup language HTML", "XML": "Extensible markup language XML",
    "CSS": "Cascading style sheets CSS", "Java": "Oracle Java", "Excel": "Microsoft Excel",
    "Azure": "Microsoft Azure software", "MATLAB": "The MathWorks MATLAB", "JIRA": "Atlassian JIRA",
    "Spark": "Apache Spark", "Hadoop": "Apache Hadoop", "Kafka": "Apache Kafka", "Hive": "Apache Hive",
    "Airflow": "Apache Airflow", "Maven": "Apache Maven", "Cassandra": "Apache Cassandra",
    "Photoshop": "Adobe Photoshop", "AutoCAD": "Autodesk AutoCAD", "Revit": "Autodesk Revit",
    "SolidWorks": "Dassault Systemes SolidWorks", "CATIA": "Dassault Systemes CATIA",
    "LabVIEW": "National Instruments LabVIEW", "Simulink": "MathWorks Simulink",
    "PowerPoint": "Microsoft PowerPoint", "SharePoint": "Microsoft SharePoint", "Visio": "Microsoft Visio",
    "SQL Server": "Microsoft SQL Server", "Power BI": "Microsoft Power BI",
    "Active Directory": "Microsoft Active Directory", "Microsoft Office": "Microsoft Office software",
    "Windows Server": "Microsoft Windows Server", "ASP.NET": "Microsoft ASP.NET",
    "PowerShell": "Microsoft PowerShell", "SAP": "SAP software", "Salesforce": "Salesforce software",
    "Google Cloud": "Google Cloud software", "Angular": "Google Angular", "Android": "Google Android",
    "Terraform": "IBM Terraform", "Ansible": "Ansible software", "Confluence": "Atlassian Confluence",
    "macOS": "Apple macOS", "iOS": "Apple iOS",
}
IGNORE = {"reduce", "act", "analyze", "ada"}  # O*NET names that also mean something else in normal text
WORD = re.compile(r"[A-Za-z0-9+#]+(?:\.[A-Za-z0-9+#]+)*")  # keeps C++, C# and Node.js in one piece


@cache
def read(name):
    return pd.read_csv(SLICE / name, dtype=str).fillna("").to_dict("records")


@cache
def skill_names():
    names = {r["skill"].lower(): r["skill"] for r in read("skills_vocab.csv")}
    names.update({short.lower(): full for short, full in SHORT_FORMS.items()})
    # One and two letter names ("C", "R", "Go") match normal text far too often.
    return {k: v for k, v in names.items() if k not in IGNORE and (len(k) > 2 or k == "c#")}


def split_sentences(text):
    # Resumes have few full stops, so line breaks and wide gaps also end a sentence.
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+|\s{3,}", text) if s.strip()]


def extract_skills(text, doc_type="resume", extractor=None):
    """Returns one row per skill per sentence. Every row carries the sentence it
    came from and the exact words (span) that named the skill.

    extractor is "lexicon" (fast word matching) or "llm" (Llama 3.1 8B with the
    provenance check, see CODE/extraction/README.md). The default comes from the
    TRACEHIRE_EXTRACTOR environment variable and is "lexicon" when it is not set.
    """
    extractor = extractor or os.getenv("TRACEHIRE_EXTRACTOR", "lexicon")
    if extractor == "llm":
        from extraction.service import extract_rows
        return extract_rows(text, doc_type)
    return extract_skills_lexicon(text)


def extract_skills_lexicon(text):
    """The word-matching extractor: the E1 lexicon baseline."""
    names, rows = skill_names(), []
    for sent_id, sentence in enumerate(split_sentences(text)):
        words, seen = list(WORD.finditer(sentence)), set()
        for i in range(len(words)):
            for j in range(i, min(i + 4, len(words))):  # try spans of 1 to 4 words
                span = sentence[words[i].start():words[j].end()]
                skill = names.get(span.lower())
                # "excel at teamwork" is not Excel: a skill name has a capital letter somewhere.
                if skill and span != span.lower() and skill not in seen:
                    seen.add(skill)
                    rows.append({"sent_id": sent_id, "sentence": sentence, "span": span, "skill": skill,
                                 "vocab": "onet", "extractor": "lexicon", "confidence": 1.0})
    return rows


def extract_llm(text, doc_type="resume", seconds=60):
    """The LLM extractor for a resume or job description that is not in our data: the model
    lists the skills and code finds each one in a sentence (extract_final_find; a skill
    written nowhere is dropped). E1 measured more recall for it than for the extractor
    skills_llm.csv was made with, at the same precision. A request covers a few sentences
    and takes about 8 seconds, so the requests go out side by side. Raises when the model
    has not answered every sentence within the time limit."""
    from concurrent.futures import ThreadPoolExecutor
    from extraction import extractors, llm, sentences
    failed, pool = len(llm.FAILURES), ThreadPoolExecutor(8)
    try:
        parts = list(pool.map(lambda batch: extractors.extract_final_find(None, doc_type, text, sentences=batch),
                              extractors.batches(sentences.split(text)), timeout=seconds))
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    if len(llm.FAILURES) > failed:
        raise RuntimeError("the model left some sentences unanswered")
    return [row for part in parts for row in part]


# The skills file that matching and advice read: the LLM extractor's skills. To go back
# to the word matcher's skills, start the page with TRACEHIRE_SKILLS_FILE=skills.csv.
# The same data is in Neo4j (CODE/graph.py); reading the file here keeps the page
# working without a database connection.
SKILLS_FILE = os.getenv("TRACEHIRE_SKILLS_FILE", "skills_llm.csv")


def shown_name(skill):
    """The name people see for a skill: "Structured query language SQL" is shown as "SQL" and
    "Troubleshooting software" as "Troubleshooting" (many O*NET names end in "software" though
    the text only says "troubleshooting"). Stored names and IDs do not change."""
    return _SHOWN.get(skill, re.sub(r" software$", "", skill))


_SHOWN = {full: name for name, full in SHORT_FORMS.items()}


def skill_key(cid):
    """One key for IDs that name the same skill: "raw:agile methodologies" and "raw:agile",
    "raw:rest apis" and "raw:rest api". O*NET IDs are already one per skill."""
    if not cid.startswith("raw:"):
        return cid
    cid = re.sub(r"\s+methodolog(y|ies)$", "", cid)
    last = cid.rsplit(" ", 1)[-1].removeprefix("raw:")
    if len(last) >= 4 and last.endswith("s") and not last.endswith(("ss", "us")) and last != "teams":
        cid = cid[:-1]
    return cid


@cache
def _skill_names(file):
    """For a skills file with a canonical_id column: the most used name of each skill key."""
    names = {}
    for r in read(file):
        if r.get("canonical_id"):
            names.setdefault(skill_key(r["canonical_id"]), Counter())[r["skill"]] += 1
    return {key: counts.most_common(1)[0][0] for key, counts in names.items()}


def same_names(rows, file=None):
    """Gives each row the name its skill goes by in the skills file, so "Agile" and
    "agile methodologies" count as one skill. Certifications (skill_class = cert)
    are not skills and are left out."""
    names = _skill_names(file or SKILLS_FILE)
    return [{**r, "skill": names.get(skill_key(r.get("canonical_id", "")), r["skill"])}
            for r in rows if r.get("skill_class") != "cert"]


@cache
def skill_rows(file=None):
    """The rows of a skills file that count as skills, each under its one name."""
    return same_names(read(file or SKILLS_FILE), file)


@cache
def _job_skills(file):
    skills = {}
    for r in skill_rows(file):
        if r["doc_type"] == "job":
            skills.setdefault(r["doc_id"], set()).add(r["skill"])
    return skills


def job_skills():
    return _job_skills(SKILLS_FILE)


@cache
def _demand(file):
    """How many postings ask for each skill."""
    return Counter(s for wanted in _job_skills(file).values() for s in wanted)


def evidence(doc_id, skill, file=None):
    """Returns the source sentences that tie a resume or a job to a skill.
    file picks the skills file to read; the default is SKILLS_FILE."""
    return [r["sentence"] for r in skill_rows(file or SKILLS_FILE) if r["doc_id"] == doc_id and r["skill"] == skill]


STATES = {"alabama": "AL", "alaska": "AK", "arizona": "AZ", "arkansas": "AR", "california": "CA",
          "colorado": "CO", "connecticut": "CT", "delaware": "DE", "district of columbia": "DC",
          "florida": "FL", "georgia": "GA", "hawaii": "HI", "idaho": "ID", "illinois": "IL", "indiana": "IN",
          "iowa": "IA", "kansas": "KS", "kentucky": "KY", "louisiana": "LA", "maine": "ME", "maryland": "MD",
          "massachusetts": "MA", "michigan": "MI", "minnesota": "MN", "mississippi": "MS", "missouri": "MO",
          "montana": "MT", "nebraska": "NE", "nevada": "NV", "new hampshire": "NH", "new jersey": "NJ",
          "new mexico": "NM", "new york": "NY", "north carolina": "NC", "north dakota": "ND", "ohio": "OH",
          "oklahoma": "OK", "oregon": "OR", "pennsylvania": "PA", "rhode island": "RI", "south carolina": "SC",
          "south dakota": "SD", "tennessee": "TN", "texas": "TX", "utah": "UT", "vermont": "VT",
          "virginia": "VA", "washington": "WA", "west virginia": "WV", "wisconsin": "WI", "wyoming": "WY"}


def in_place(location, where):
    """True if a posting's location ("Austin, TX") is in `where`: a state name or code, or a city."""
    where = where.strip()
    code = STATES.get(where.lower(), where.upper() if len(where) == 2 else None)
    if code:
        return location.endswith(", " + code)
    return where.lower() in location.lower()


def has_role(title, role):
    """True if every word of the role ("data engineer") is in the posting's title."""
    return all(w in title.lower() for w in re.findall(r"\w+", role.lower()) if len(w) > 2)


def match_jobs(skills, k=10, where="", role=""):
    """Returns the k closest postings. Each one has a score and the skills the
    person shares with it and is missing for it, the most asked-for missing skill first.
    where and role keep only postings in a place or with a role's words in the title."""
    # Plain skill overlap (Jaccard). E2 compares it with TF-IDF, Sentence-BERT and LightGCN.
    skills, demand = set(skills), _demand(SKILLS_FILE)
    jobs = {r["job_id"]: r for r in read("postings.csv")
            if (not where or in_place(r["location"], where)) and (not role or has_role(r["title"], role))}
    scored = [(len(skills & wanted) / len(skills | wanted), job_id, wanted)
              for job_id, wanted in job_skills().items() if job_id in jobs and skills & wanted]
    return [{**jobs[job_id], "score": round(score, 3), "shared": sorted(skills & wanted),
             "missing": sorted(wanted - skills, key=lambda s: (-demand[s], s))} for score, job_id, wanted in sorted(scored, reverse=True)[:k]]


def skills_to_learn(skills, k=10, where="", role=""):
    """Returns the missing skills that the 100 closest postings ask for most, with the
    O*NET hot technology and in demand flags and the median yearly pay those postings
    list ("pay", empty when fewer than 3 of them list one)."""
    flags = {r["skill"]: r for r in read("skills_vocab.csv")}
    jobs = match_jobs(skills, k=100, where=where, role=role)
    counts, pay = Counter(), {}
    for job in jobs:
        for s in job["missing"]:
            counts[s] += 1
            if job.get("normalized_salary"):
                pay.setdefault(s, []).append(float(job["normalized_salary"]))
    # Skills the LLM found that are not in the O*NET list (vocab = none) have no flags.
    return [{"skill": s, "postings": n, "of": len(jobs), "hot": flags.get(s, {}).get("hot", ""),
             "in_demand": flags.get(s, {}).get("in_demand", ""),
             "pay": round(float(pd.Series(pay[s]).median()), -3) if len(pay.get(s, [])) >= 3 else ""}
            for s, n in counts.most_common(k)]


def similar_companies(skills, k=5, where="", role=""):
    """The companies with the most postings among the 100 closest to these skills: who
    hires people like this. Each has its postings, their titles and the skills shared."""
    by = {}
    for job in match_jobs(skills, k=100, where=where, role=role):
        if job.get("company_name"):
            by.setdefault(job["company_name"], []).append(job)
    top = sorted(by.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:k]
    return [{"name": name, "company_id": jobs[0]["company_id"], "postings": len(jobs),
             "titles": list(dict.fromkeys(j["title"] for j in jobs))[:3],
             "shared": [s for s, _ in Counter(s for j in jobs for s in j["shared"]).most_common(5)]}
            for name, jobs in top]


def company_profile(company_id):
    """Returns the company's row from the dataset, how many of our postings it
    has, and the skills those postings ask for most."""
    company = next((r for r in read("companies.csv") if r["company_id"] == company_id), {})
    posted = [r["job_id"] for r in read("postings.csv") if r["company_id"] == company_id]
    wanted = job_skills()
    hiring = Counter(s for job_id in posted for s in wanted.get(job_id, ()))
    return {**company, "postings": len(posted), "hiring_for": [s for s, _ in hiring.most_common(10)]}


def answer_baseline(question, resume_text):
    """The plain LLM: the question and the resume, nothing else (CODE/agents.py)."""
    import agents  # imported here: agents imports this module
    return agents.answer_baseline(question, resume_text)


def answer_tracehire(question, resume_text):
    """The LangGraph orchestrator: routes the question to one agent, which answers
    only from cited sources (CODE/agents.py)."""
    import agents
    return agents.answer_tracehire(question, resume_text)


if __name__ == "__main__":
    rows = extract_skills("Built data pipelines in Python and Spark on AWS.   I excel at teamwork.")
    assert {r["skill"] for r in rows} == {"Python", "Apache Spark", "Amazon Web Services AWS software"}, rows
    assert all(r["span"] in r["sentence"] for r in rows)  # no source sentence, no skill
    assert set(SHORT_FORMS.values()) <= {r["skill"] for r in read("skills_vocab.csv")}
    assert skill_key("raw:agile methodologies") == skill_key("raw:agile") == "raw:agile"
    assert shown_name("Troubleshooting software") == "Troubleshooting" and shown_name("Structured query language SQL") == "SQL"
    assert skill_key("raw:rest apis") == "raw:rest api" and skill_key("raw:ms teams") == "raw:ms teams"
    assert in_place("Austin, TX", "Texas") and in_place("Austin, TX", "tx") and in_place("Austin, TX", "austin")
    assert not in_place("Austin, TX", "California") and has_role("Senior Data Engineer", "data engineer")
    assert all(in_place(j["location"], "CA") for j in match_jobs({"Python", "SQL"}, k=20, where="California"))
    assert skill_key("raw:sas") == "raw:sas" and skill_key("onet:microsoft teams") == "onet:microsoft teams"

    docs = [("resume", r["resume_id"], r["text"]) for r in read("resumes.csv")]
    docs += [("job", r["job_id"], r["description"]) for r in read("postings.csv")]
    found = [{"doc_id": doc_id, "doc_type": doc_type, **row}
             for doc_type, doc_id, text in docs for row in extract_skills(text)]
    pd.DataFrame(found).to_csv(SLICE / "skills.csv", index=False)

    top = match_jobs({"Python", "Apache Spark"}, k=3)
    assert top and all(set(j["shared"]) <= {"Python", "Apache Spark"} for j in top)
    assert evidence(found[0]["doc_id"], found[0]["skill"], "skills.csv") and not evidence("no such id", "Python")
    print("checks passed, skills.csv has", len(found), "rows")
