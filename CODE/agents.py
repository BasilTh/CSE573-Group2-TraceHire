"""TraceHire's agents: a LangGraph orchestrator that sends each question to one agent.

    read_resume -> route -> one of: match, advice, network, company, fit, data, resume, other -> check

Every agent answers only from numbered sources it is handed (resume sentences S,
job postings J, skill counts A, company facts C) and must cite them like [S1].
Job postings shown to the person are live ones from company job boards (live_jobs.py);
the stored 2024 postings only tell which role types a resume fits, and back the experiments.
Facts about the stored postings (the ones closest to a resume, what a company hires for) are
asked of the Neo4j knowledge graph (graph.py), with the files as a fallback (see stored below).
The check step drops citations that point nowhere and lists every cited source
in full under the answer, so each claim can be traced back to its evidence.
answer_baseline is the plain LLM with no sources, for the side-by-side screen (E4).

The LLM is the ASU Research Computing API (see .env.example). The model is
llama4-scout-17b unless TRACEHIRE_MODEL says otherwise.
"""
import json
import os
import re
import sys
import time

import requests
from functools import cache
from pathlib import Path
from typing import TypedDict
from urllib.parse import quote

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

import graph as kg
import live_jobs
import pipeline
import text2sql

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
MODEL = os.getenv("TRACEHIRE_MODEL", "llama4-scout-17b")
# The extractor that reads a pasted job description uses the same API and model, unless .env says otherwise.
os.environ.setdefault("EXTRACTION_BASE_URL", os.getenv("OPENAI_BASE_URL", "https://openai.rc.asu.edu/v1"))
os.environ.setdefault("EXTRACTION_MODEL", MODEL)
RESUME_LIMIT = 12000  # characters of resume text the baseline sees (about 3,000 tokens)

ROUTES = {
    "match": "finding jobs for the person, which jobs fit them, or how well they fit a kind of role, "
             "also for a role or a place (such as \"data engineer jobs in Texas\")",
    "advice": "which skills to learn next to get more or better jobs",
    "network": "which companies or employers hire people like the person, or who to connect with",
    "company": "facts about a company: what it does, where it is, what it hires for",
    "data": "statistics over our stored 2024 job postings, not finding jobs for the person: "
            "how many postings ask for a skill, pay, places, companies, experience levels",
    "fit": "how well the person fits a job description they pasted into the question",
    "resume": "anything the person's own resume says about them (their name, schooling, experience, skills), "
              "or how to improve the resume itself",
    "other": "a greeting, thanks or small talk, or a question that is not about jobs, skills, "
             "companies or the resume, or a request to write a message or email to someone",
}
HELLO = ("Hi! I'm TraceHire. Ask me which jobs fit your resume, which skills to learn next, how to improve "
         "your resume, or about a company in our data.")
OFF_TOPIC = ("I can't answer that: it is outside our job and resume data. I can tell you which jobs fit your "
             "resume, which skills to learn next, how to improve your resume, or about a company in our data.")
GREETING = re.compile(r"\W*(hi|hello|hey|yo|thanks|thank you|good (morning|afternoon|evening))\b[\w\s]{0,20}\W*", re.I)
PASTED = 400  # characters: a longer question holds a pasted job description, which goes to the fit agent
# One citation group: [S1], [S1, S8], [A1-A8], [S2 and S5]. S resume sentences, J stored postings,
# A counts, C company facts, P sentences of a pasted job description, W web search results,
# D a query over the job database and its result.
GROUP = re.compile(r"\[\s*([SJACPWD]\d+(?:\s*(?:,|-|–|and)\s*[SJACPWD]?\d+)*)\s*\]")

RULES = """You are TraceHire, a career coach. Use ONLY the numbered sources below.
Speak to the person directly as "you" and "your", in plain, warm words, like a coach who is on
their side. Start with the answer itself: no praise and no greeting before it.
After every sentence that states a fact about the person, a job, a company or a skill,
cite its sources at the END of the sentence, each in its own brackets, for example [S2] or
[S2][J1]. Never write ranges such as [S1-S5]. A citation is never a word in the sentence:
always write the job title, company or skill by name, never "[J1] is a good fit", and quote a
resume sentence's own words, never "in [S3] you mention".
Make the answer easy to scan: one short opening sentence, then, when you name several things
(postings, skills, companies, tips), a bulleted list with one bullet each: the name in bold
first, then one or two short sentences. Every bullet ends with its sources in brackets, like any
other sentence.
Use everyday skill names (say SQL, AWS, Java), not long catalogue names.
Never say the person has a skill unless an S source shows it. If the sources do not answer
the question, say so in a plain sentence with no brackets. Square brackets are ONLY for source
ids: never write placeholders or notes in brackets, such as [Your Name] or [no source].
Do not use outside knowledge. No closing remarks. Keep it under 150 words."""


class State(TypedDict, total=False):
    question: str
    resume_text: str
    rows: list
    route: str
    sources: dict
    answer: str
    text: str      # the answer alone, with only its valid citations
    cited: list    # the sources it cites, in the order they first appear
    dropped: list  # citations that pointed to no source and were removed
    filters: dict  # match, advice and network: the place ("where") and role the question names, if any
    roles: list    # match, advice and network: the role types the live postings were picked for
    jobs: list     # match: the live postings, with the skills the person shares and lacks
    learn: list    # advice: the skills to learn, counted over live postings
    companies: list  # network: the companies among the live postings
    fit: dict      # fit agent only: the pasted posting's skills the resume shows ("have") and lacks ("lack")
    looking: dict  # match: the job type ("kind") and the most years of experience ("years") the person chose


@cache
def llm():
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("No OPENAI_API_KEY. Copy .env.example to .env and add your Voyager key.")
    return ChatOpenAI(model=MODEL, api_key=key, temperature=0, max_tokens=900, max_retries=1,
                      # 5 s to connect, so an unreachable API fails fast instead of spinning for minutes
                      timeout=(5, 90, 90, 5),
                      base_url=os.getenv("OPENAI_BASE_URL", "https://openai.rc.asu.edu/v1"))


def ask(system, user):
    return llm().invoke([("system", system), ("user", user)]).content.strip()


def first_name(resume_text):
    """The person's first name, when the top of the resume gives one. The name the LLM returns
    is used only if it is written there, so the greeting never makes a name up."""
    top = resume_text[:600]
    name = ask('This is the top of a resume. Reply with the first name of the person it belongs to, as one '
               'word. Reply "none" if it does not give a name.', top).strip(" .\"'")
    return name.title() if name.isalpha() and name.lower() != "none" and name.lower() in top.lower() else ""


def answer_baseline(question, resume_text):
    """The plain LLM: the question and the resume, no sources, no checks."""
    return ask("You are a career coach. Answer the user's question about their resume.",
               f"My resume:\n{resume_text[:RESUME_LIMIT]}\n\nQuestion: {question}")


def web_search(query, k=4):
    """Titles, addresses and snippets from the API's web search (a SearXNG server run by ASU
    Research Computing). Only the query leaves for the public search engines."""
    r = requests.post(os.getenv("OPENAI_BASE_URL", "https://openai.rc.asu.edu/v1").rstrip("/") + "/search",
                      headers={"Authorization": f"Bearer {os.getenv('OPENAI_API_KEY', '')}"},
                      json={"query": query, "max_results": k}, timeout=30)
    r.raise_for_status()
    return r.json().get("results", [])



def sentence_sources(rows, only=None):
    """S sources: one per resume sentence that names a skill, with the skills it names."""
    by_sentence = {}
    for r in rows:
        if only is None or r["skill"] in only:
            by_sentence.setdefault(r["sentence"], []).append(r["skill"])
    return {f"S{i}": f'"{s[:300]}" (names: {", ".join(dict.fromkeys(skills))})'
            for i, (s, skills) in enumerate(by_sentence.items(), 1)}


def job_source(job, text_chars=0):
    company = job.get("company_name") or "unknown company"
    posted = f' Posted {job["posted"]}.' if job.get("posted") else ""
    posted += f' Lists yearly pay of about ${job["pay"]:,.0f}.' if job.get("pay") else ""
    text = f'{job["title"]} at {company}, {job["location"]}.{posted} Shares with the person: {", ".join(job["shared"]) or "none"}.'
    text += f' Asks for that the person lacks: {", ".join(job["missing"][:8]) or "none"}.'
    if text_chars:
        text += f' Posting text: "{" ".join(job["description"].split())[:text_chars]}"'
    return text


GRAPH_RETRY = 300  # seconds to stay on the files after Neo4j failed to answer
_graph_failed = 0.0


def stored(ask_graph, ask_files):
    """A fact about the stored data, asked of the Neo4j knowledge graph. When Neo4j does not
    answer (no login in .env, the free instance asleep, no network), the same fact is read from
    the files the graph was loaded from. `python CODE/graph.py check` shows both give one answer."""
    global _graph_failed
    if time.time() - _graph_failed > GRAPH_RETRY:
        try:
            return ask_graph()
        except Exception as e:  # any login, network or driver error: the files hold the same facts
            _graph_failed = time.time()
            print(f"Neo4j did not answer ({type(e).__name__}), reading the files instead.", file=sys.stderr)
    return ask_files()


def company_source(company_id):
    c = pipeline.company_profile(company_id)
    if not c.get("name"):
        return None
    c.update(stored(lambda: kg.company_hiring(company_id), dict))  # postings and hiring_for, from the graph
    place = ", ".join(x for x in (c.get("city"), c.get("state"), c.get("country")) if x)
    about = " ".join(c.get("description", "").split())[:600]
    return (f'{c["name"]} ({place}). About: "{about}". Postings in our data: {c["postings"]}. '
            f'Those postings ask most for: {", ".join(c["hiring_for"][:8]) or "no skills found"}.')



def read_resume(state):
    rows = state.get("rows") or pipeline.extract_skills(state["resume_text"])
    return {"rows": rows}


def route(state):
    if state.get("route"):  # the page already asked, to know whether to offer the job choices first
        return {"route": state["route"]}
    if len(state["question"]) > PASTED:
        return {"route": "fit"}
    menu = "\n".join(f"{name}: {what}" for name, what in ROUTES.items())
    reply = ask(f"Pick the one agent that should answer the question. Reply with its name only.\n{menu}",
                state["question"]).lower()
    picked = next((name for name in ROUTES if name in reply), None)
    if not picked:  # the LLM did not name an agent: fall back on keywords
        q = state["question"].lower()
        picked = ("resume" if "resume" in q else
                  "advice" if any(w in q for w in ("learn", "improve", "next")) else
                  "match" if any(w in q for w in ("job", "role", "fit", "match")) else "resume")
    return {"route": picked}


def skills_of(state):
    return {r["skill"] for r in state["rows"]}


def filters(question):
    """The place and the role a question names ("jobs in Texas", "to become a data engineer"), or "".
    A place is a US state, a state code or a city; a role is a job title."""
    reply = ask('Read the question. Reply with JSON only: {"where": "...", "role": "..."}. "where" is the US '
                'state or city the person wants to work in, "role" the job title they aim for. Use "" for '
                'either one the question does not name. Skills are not roles.', question)
    try:
        found = json.loads(re.search(r"\{.*\}", reply, re.S).group(0))
    except (AttributeError, ValueError):
        return {"where": "", "role": ""}
    return {k: str(found.get(k) or "").strip() for k in ("where", "role")}


_ROLES = {}


def role_types(skills):
    """The resume's role types, kept once found. An empty answer (a bad LLM reply) is not kept,
    so the next question asks again instead of saying "no postings" until the page restarts."""
    if skills not in _ROLES:
        roles = _role_types(skills)
        if not roles:
            return ()
        _ROLES[skills] = roles
    return _ROLES[skills]


def _role_types(skills):
    """Two or three role types a resume fits (such as "data engineer"), named by the LLM from the
    titles of the 30 stored postings whose skills are closest to it. skills: a frozenset."""
    titles = [j["title"] for j in stored(lambda: kg.closest_jobs(skills, k=30),
                                         lambda: pipeline.match_jobs(skills, k=30))]
    if not titles:
        return ()
    reply = ask('These are the titles of the job postings closest to a resume. Reply with JSON only: a list of '
                'two or three short role names, two or three plain words each, in lower case, with no seniority '
                'words (for example ["data engineer", "software engineer"]). Name the kinds of roles most of '
                'these titles have in common.', "\n".join(titles))
    try:
        roles = json.loads(re.search(r"\[.*\]", reply, re.S).group(0))
    except (AttributeError, ValueError):
        return ()
    return tuple(str(r).strip().lower() for r in roles if str(r).strip())[:3]


def live(state, f, k, per_company=2, looking=None):
    """The roles (the question's own role, else the resume's role types) and the k live postings
    for them closest to the person's skills, at most `per_company` from one company (0: no limit).
    looking: the job type and years of experience the person chose, if any.
    Raises when no job board answers."""
    roles = (f["role"],) if f["role"] else role_types(frozenset(skills_of(state)))
    return list(roles), live_jobs.candidates(skills_of(state), roles, k, f["where"], per_company, **(looking or {}))


def warm(skills, looking=None):
    """Starts reading the live postings for a resume's role types, so the first answer waits less.
    The page calls it in the background when a resume is read (for a full time job, the usual pick)
    and again as soon as the person picks a job type and experience. These are the same postings
    `match_agent` reads for that choice, so its answer finds them read or half read."""
    try:
        live_jobs.start_reading(live_jobs.candidates(skills, role_types(frozenset(skills)), 10, per_company=2,
                                                     **(looking or {"kind": "full time"})))
    except Exception:
        pass  # the answers will try again, and say what went wrong


def read_live(jobs, skills, seconds=90):
    """The postings whose skills were read in time, with the main skills the person shares and lacks,
    the ones they share the largest part of first."""
    jobs = live_jobs.compare([j for j in live_jobs.read_skills(jobs, seconds) if j["rows"]], skills)
    # By the share of the posting's main skills the person has. The +3 keeps a posting that
    # needs one skill from beating one where the person has 7 of 10.
    return sorted(jobs, key=lambda j: -len(j["shared"]) / (len(j["shared"]) + len(j["missing"]) + 3))


def for_roles(roles, f):
    """The live postings a source counts, in words."""
    text = "live postings on company job boards for " + " or ".join(f'"{r}"' for r in roles) + " roles"
    return text + (f' in {f["where"]}' if f["where"] else "")


def match_agent(state):
    f = filters(state["question"])
    # Without choices these are the same ten the page starts reading when the resume comes in.
    roles, jobs = live(state, f, 10, looking=state.get("looking"))
    if not jobs:
        return {"filters": f, "roles": roles, "sources": {}, "answer": no_postings(f, roles, state.get("looking"))}
    jobs = read_live(jobs, skills_of(state))
    if not jobs:
        return {"filters": f, "roles": roles, "sources": {}, "answer": NOT_READ}
    # A posting fits when the person has at least two of its main skills and at least a quarter of them.
    jobs = [j for j in jobs if len(j["shared"]) >= 2 and 4 * len(j["shared"]) >= len(j["shared"]) + len(j["missing"])][:5]
    if not jobs:
        return {"filters": f, "roles": roles, "sources": {}, "answer": no_fit(state, f, roles)}
    sources = {f"J{i}": job_source(j) for i, j in enumerate(jobs, 1)}
    sources |= sentence_sources(state["rows"], only={s for j in jobs for s in j["shared"]})
    task = (f"First say in one sentence that the kinds of roles that fit the person are {' and '.join(roles)}, "
            "and why, using the skills the J sources say they share. Then give "
            # The exact number, so the model does not add a bullet saying no other postings are available.
            + ("the one posting in the J sources", "the two postings in the J sources",
               "the first three postings in the J sources, in the order given")[min(len(jobs), 3) - 1]
            + ", one bullet each: the title and the company in bold, then one sentence that starts \"You have\" "
            "with the skills the person shares with it and says which one or two skills it also asks for. "
            "Stop after the last of these bullets. Say nothing about other "
            "postings or about what the sources leave out. These are live postings from company job boards.")
    return {**answer(state, sources, task), "filters": f, "roles": roles, "jobs": jobs}


def advice_agent(state):
    f = filters(state["question"])
    roles, jobs = live(state, f, 10)
    if not jobs:
        return {"filters": f, "roles": roles, "sources": {}, "answer": no_postings(f, roles)}
    learn = live_jobs.skills_to_learn(read_live(jobs, skills_of(state)), skills_of(state), k=8)
    if not learn:
        return {"filters": f, "roles": roles, "sources": {}, "answer": NOT_READ}
    def line(s):
        text = f'{s["skill"]}: asked for in {s["postings"]} of the {s["of"]} {for_roles(roles, f)}'
        text += " (an O*NET hot technology)" if s["hot"] == "Y" else ""
        return text + (f'; the median yearly pay those postings list is ${s["pay"]:,.0f}' if s["pay"] else "")
    sources = {f"A{i}": line(s) for i, s in enumerate(learn, 1)}
    sources |= sentence_sources(state["rows"])
    task = ("Recommend three skills to learn next, taken only from the A sources, in their order: the "
            "person already has every skill in the S sources. Write one short opening sentence, then a bulleted list "
            "with one bullet per skill: the skill name in bold, then one sentence saying how many of the "
            "live postings for the person's roles ask for it (A sources) and which current skill it builds "
            "on (S sources). If an A source gives the pay, mention it.")
    return {**answer(state, sources, task), "filters": f, "roles": roles, "learn": learn}


def network_agent(state):
    """Network Expansion: the companies with the most live postings for the resume's role types.
    The skills they share are the person's skills the postings' text names (no LLM reading)."""
    f = filters(state["question"])
    roles, jobs = live(state, f, 60, per_company=0)
    if not jobs:
        return {"filters": f, "roles": roles, "sources": {}, "answer": no_postings(f, roles)}
    by = {}
    for j in jobs:
        by.setdefault(j["company_name"], []).append(j)
    companies = [{"name": name, "postings": len(js), "titles": list(dict.fromkeys(j["title"] for j in js))[:3],
                  "shared": sorted(set().union(*(j["mentions"] for j in js)))[:8]}
                 for name, js in sorted(by.items(), key=lambda x: -len(x[1]))[:5]]
    sources = {f"C{i}": f'{c["name"]}: {c["postings"]} of the {len(jobs)} {for_roles(roles, f)} that name the '
                        f'most of the person\'s skills, for roles such as {"; ".join(c["titles"])}. Their postings '
                        f'name skills the person has: {", ".join(c["shared"]) or "none"}.'
               for i, c in enumerate(companies, 1)}
    sources |= sentence_sources(state["rows"], only={s for c in companies for s in c["shared"]})
    task = ("Name the companies in the C sources that hire people like the person, one bullet each: the "
            "company in bold, then the kinds of roles it posts and the skills they share. If a name is a job "
            "board or a recruiting agency, say so. End with one sentence on how to grow a network there: follow the company, look for its "
            "recruiters and people in those roles, and ask for a short informational chat. Do not invent "
            "people's names. These are live postings from company job boards.")
    return {**answer(state, sources, task), "filters": f, "roles": roles, "companies": companies}


NOT_READ = ("I found live postings for your roles, but the language model could not read their skills in time. "
            "It keeps reading in the background, so ask again in a minute.")


def no_postings(f, roles, looking=None):
    what = " or ".join(f'"{r}"' for r in roles) or "your kind of"
    where = f' in {f["where"]}' if f["where"] else ""
    if looking:
        kind = "internships" if looking.get("kind") == "internship" else "full time jobs"
        return (f"None of the live postings on the {live_jobs.companies()} company job boards we read today are "
                f"{kind} for {what} roles{where}{' at your level of experience' if 'years' in looking else ''}. "
                "Change the job type or ask about a broader role.")
    return (f"None of the live postings on the {live_jobs.companies()} company job boards we read today are for "
            f"{what} roles{where}. Try a nearby state, a broader role, or ask without one.")


def no_fit(state, f, roles):
    """The answer when no live posting fits: say so, and give the person what to search for elsewhere
    (the role types, and the skills they share with the closest stored postings)."""
    skills = skills_of(state)
    close = stored(lambda: kg.closest_jobs(sorted(skills), k=30), lambda: pipeline.match_jobs(skills, k=30))
    count = {}
    for j in close:
        for s in j["shared"]:
            count[s] = count.get(s, 0) + 1
    strong = [pipeline.shown_name(s) for s in sorted(count, key=lambda s: -count[s])[:5]]
    where = f' in {f["where"]}' if f["where"] else ""
    links = ", ".join(f"[{r}](https://www.linkedin.com/jobs/search/?keywords={quote(r)})" for r in roles)
    text = (f"I could not find a live posting{where} today that fits your resume well. The closest ones ask for "
            f"skills that are mostly not in your resume, so I am not listing them. I read the job boards of "
            f"{live_jobs.companies()} companies, and most of them are technology companies, so they do not "
            f"cover every kind of role.\n\nYour resume is closest to these kinds of roles: {links}. Each "
            "name opens a LinkedIn job search for it.")
    if strong:
        text += f" Add your strongest skills as search words: {', '.join(strong)}."
    titles = list(dict.fromkeys(j["title"].strip() for j in close))[:3]
    if titles:
        text += (" In our stored 2024 postings, the ones closest to your resume had titles such as "
                 f"{', '.join(titles)}, so those are good search words too.")
    return text


def live_pick(state):
    """The live posting a company question is about: the best one from the company the
    question names, else the person's top live match. None when there is neither."""
    q, skills = state["question"].lower(), skills_of(state)
    named = [j for j in live_jobs.postings() if len(j["company_name"]) > 2 and j["company_name"].lower() in q]
    if named:
        roles = role_types(frozenset(skills))
        named = [{**j, "mentions": live_jobs._mentions(j["description"][:live_jobs.TEXT_LIMIT], skills)} for j in named]
        named.sort(key=lambda j: (any(pipeline.has_role(j["title"], r) for r in roles), len(j["mentions"])), reverse=True)
        jobs = named[:1]
    elif any(c["name"].lower() in q for c in pipeline.read("companies.csv") if len(c["name"]) > 3):
        return None  # a stored company with no live postings
    else:
        jobs = live(state, {"where": "", "role": ""}, 1)[1]
    jobs = read_live(jobs, skills)
    return jobs[0] if jobs else None


def stored_company(question, job):
    """The stored company with the live posting's company name, or the one the question names."""
    names = [job["company_name"].lower()] if job else []
    for c in pipeline.read("companies.csv"):
        if c["name"].lower() in names or (len(c["name"]) > 3 and c["name"].lower() in question.lower()):
            return c["company_id"]
    return None


def company_agent(state):
    job = live_pick(state)
    company_id = stored_company(state["question"], job)
    sources = {}
    if company_id and (c := company_source(company_id)):
        sources["C1"] = c
    if job:
        sources["J1"] = job_source(job)
    name = job["company_name"] if job else pipeline.company_profile(company_id).get("name") if company_id else None
    if name:
        try:
            for i, w in enumerate(web_search(f"{name} company"), 1):
                sources[f"W{i}"] = f'{w["title"]} ({w["url"]}): "{" ".join((w.get("snippet") or "").split())[:300]}"'
        except requests.RequestException:
            pass  # no web results: answer from our data alone
    task = ("Answer the question about the company. C sources are our 2024 dataset, J is a live posting; W sources are web "
            "search results, which can be out of date or about another company with the same name, so "
            "use them only when they clearly describe this company.")
    return answer(state, sources, task)


def fit_agent(state):
    """A job description pasted into the question: its skills are read with the same LLM
    extractor and quote check as our postings, then compared with the resume's skills."""
    try:
        rows = pipeline.extract_llm(state["question"], "job")
    except Exception:  # the model is down or too slow: fall back on the word matcher
        rows = pipeline.extract_skills(state["question"], "job", extractor="lexicon")
    rows = pipeline.same_names(rows)
    wanted, have = {r["skill"] for r in rows}, skills_of(state)
    if not wanted:
        return {"sources": {}, "answer": "I could not find any skills in the job description you pasted."}
    shared, lack = sorted(wanted & have), sorted(wanted - have)
    sources = {"P1": f'The pasted job description asks for {len(wanted)} skills. Your resume shows {len(shared)}: '
                     f'{", ".join(shared) or "none"}. Not in your resume: {", ".join(lack) or "none"}.'}
    by_sentence = {}
    for r in rows:
        by_sentence.setdefault(r["sentence"], []).append(r["skill"])
    sources |= {f"P{i}": f'"{s[:300]}" (names: {", ".join(dict.fromkeys(k))})'
                for i, (s, k) in enumerate(by_sentence.items(), 2)}
    sources |= sentence_sources(state["rows"], only=set(shared))
    task = ("The person pasted a job description (P sources) and asks how well they fit it. Say in one "
            "sentence how many of its skills they show (P1). Then, under the bold line \"Where you match\", one "
            "bullet for each of the strongest matches: the skill in bold, the resume words that show it (S) and "
            "the job words that ask for it (P). Then, under the bold line \"What is missing\", one bullet for "
            "each of the two or three most important skills they lack. Do not judge anything the sources do not cover.")
    return {**answer(state, sources, task), "fit": {"have": shared, "lack": lack}}


def data_agent(state):
    """Text2SQL: the LLM writes a SQLite query over our postings, we run it read-only, and the
    query with its result is the one source the answer may use."""
    try:
        sql, columns, rows = text2sql.ask(state["question"], ask)
    except Exception as e:
        return {"sources": {}, "answer": f"I could not answer that from our job data ({e})."}
    sources = {"D1": f"Query on our 2,000 stored postings: {sql}  Result: {text2sql.as_text(columns, rows)}"}
    task = ("Answer the question from the query result in D1, in one or two sentences, and cite D1. The "
            "numbers describe the job postings, not the person, so write \"Our data has\", not \"You have\". "
            "Say that it covers our 2,000 stored postings from 2024, not the whole job market.")
    return answer(state, sources, task)


def resume_agent(state):
    task = ("Answer from the resume sentences. If the person asks how to improve the resume, give three to "
            "five bullets. Each bullet starts with a short name for the change in bold, then quotes the few "
            "words of the resume it is about and says in one or two sentences how to make them stronger. "
            "Describe what to add in words, without placeholder letters such as $X. "
            "Never write a number or a percentage that is not in the resume, not even as an example: say in "
            "words which kind of number to add (how many, how much faster, what share).")
    sources = sentence_sources(state["rows"])
    # Lines with no skill (the name, schools, dates) answer questions such as "what is my name".
    known = {r["sentence"] for r in state["rows"]}
    rest = [s for s in pipeline.split_sentences(state.get("resume_text", "")[:RESUME_LIMIT]) if s not in known][:40]
    sources |= {f"S{len(sources) + i}": f'"{s[:300]}" (names: no skill)' for i, s in enumerate(rest, 1)}
    out = answer(state, sources, task)
    # The model still offers made-up figures as examples ("by 30%"). One the resume does not hold becomes a blank.
    held = " ".join(sources.values())
    out["answer"] = re.sub(r"(?<![\w.])(?:\d+(?:\.\d+)?|[XYN])%",
                           lambda m: m[0] if m[0] in held else "(your number)%", out["answer"])
    return out


def other_agent(state):
    """Greetings and off-topic questions get a fixed reply: no LLM call, no sources."""
    return {"sources": {}, "answer": HELLO if GREETING.fullmatch(state["question"]) else OFF_TOPIC}


def answer(state, sources, task):
    if not sources:
        return {"sources": {}, "answer": "I could not find any evidence in our data for this question."}
    listing = "\n".join(f"[{k}] {v}" for k, v in sources.items())
    text = ask(f"{RULES}\n\n{task}", f"Sources:\n{listing}\n\nQuestion: {state['question']}")
    return {"sources": sources, "answer": text}


def shown(text):
    """An answer without its citation codes, as the person reads it."""
    cite = r"(?:\[[SJACPWD]\d+\]\s*)+"
    # A citation used as a word ("In [S3], you ...", "as seen in [S4].") would leave a hole in the sentence.
    text = re.sub(rf",?\s*\b(?:as (?:seen|shown|mentioned) )?(?:in|from)\s+{cite}(?=[.;:)])", "", text, flags=re.I)
    text = re.sub(rf"\b(in|from)\s+{cite},?\s*(\w)", lambda m: m[2].upper() if m[1][0].isupper() else m[2], text, flags=re.I)
    return re.sub(r"\s*\[[SJACPWD]\d+\]", "", text)


def expand(group):
    """'S1, S8' -> [S1, S8]; 'A1-A3' -> [A1, A2, A3]."""
    ids = []
    for part in re.split(r"\s*(?:,|\band\b)\s*", group.strip()):
        if m := re.fullmatch(r"([SJACPWD])(\d+)\s*[-–]\s*[SJACPWD]?(\d+)", part):
            ids += [f"{m[1]}{i}" for i in range(int(m[2]), int(m[3]) + 1)]
        elif re.fullmatch(r"[SJACPWD]\d+", part):
            ids.append(part)
    return ids


def check(state):
    """The provenance check on the answer: each citation is split into single
    sources, citations to unknown sources are removed, every cited source is listed
    in full, and an answer with no citations is flagged."""
    sources, cited, dropped = state.get("sources", {}), [], set()

    def keep_known(m):
        ids = expand(m.group(1))
        cited.extend(i for i in ids if i in sources)
        dropped.update(i for i in ids if i not in sources)
        return "".join(f"[{i}]" for i in ids if i in sources)

    text = GROUP.sub(keep_known, state["answer"])
    text = re.sub(r" ?\[[^\]\[]*\bsources?\b[^\]\[]*\]", "", text, flags=re.I)  # notes such as [no source]
    cited = list(dict.fromkeys(cited))
    if state["route"] == "other":
        return {"answer": text, "text": text, "cited": [], "dropped": []}
    parts = [text]
    if sources and not cited:
        parts.insert(0, "> **Warning:** this answer cites no sources, so it cannot be checked.")
    if cited:
        parts.append("**Sources**\n" + "\n".join(f"- [{c}] {sources[c]}" for c in cited))
    if dropped:
        parts.append(f"_Removed citations to sources that do not exist: {', '.join(sorted(dropped))}._")
    parts.append(f"_Answered by the {state['route']} agent ({MODEL})._")
    return {"answer": "\n\n".join(parts), "text": text, "cited": cited, "dropped": sorted(dropped)}


AGENTS = {"match": match_agent, "advice": advice_agent, "network": network_agent,
          "company": company_agent, "fit": fit_agent, "data": data_agent, "resume": resume_agent, "other": other_agent}


@cache
def graph():
    g = StateGraph(State)
    g.add_node("read_resume", read_resume)
    g.add_node("route", route)
    g.add_node("check", check)
    for name, fn in AGENTS.items():
        g.add_node(name, fn)
        g.add_edge(name, "check")
    g.set_entry_point("read_resume")
    g.add_edge("read_resume", "route")
    g.add_conditional_edges("route", lambda s: s["route"], {name: name for name in AGENTS})
    g.add_edge("check", END)
    return g.compile()


def run(question, resume_text, rows=None, looking=None, route=""):
    """Runs the graph and returns the whole final state (answer, route, sources).
    looking: {"kind": "internship" or "full time", "years": the most years of experience the person has};
    the match agent then lists only such postings. route: the agent to use, when the caller already knows it."""
    return graph().invoke({"question": question, "resume_text": resume_text, "rows": rows or [],
                           "looking": looking or {}, "route": route})


def answer_tracehire(question, resume_text, rows=None):
    """The orchestrator's answer as Markdown. rows: skill rows already extracted
    (for example from skills_llm.csv); without them the resume text is extracted."""
    return run(question, resume_text, rows)["answer"]
