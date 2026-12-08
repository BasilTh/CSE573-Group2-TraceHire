"""Live job postings from company job boards, for the chat's job and skill answers.

Many companies publish their openings through Greenhouse, Lever or Ashby, which offer
free public job board APIs (no key, no login, no scraping). We read the boards in BOARDS,
keep the US postings, and cache them on disk for the day in DATA/cache/live.

A posting's skills are read with the same LLM extractor and quote check as our stored
postings (pipeline.extract_llm), so every skill points back to a sentence of the posting.
One more request then picks the skills the job mainly needs out of those (see _main), and the
match counts are over these. The extractor caches its answers, so a posting is only read once.

Live postings change every day, so experiments E1 to E3 use only the stored 2024
postings. E4 asks the agents, so its job and skill answers use the day's live postings.

    python CODE/live_jobs.py            # fetch the boards and print how many US postings each has
"""
import html
import json
import re
import threading
import time
from statistics import median
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import date, datetime, timezone
from functools import lru_cache
from itertools import zip_longest

import requests

import pipeline

CACHE = pipeline.SLICE.parent / "cache" / "live"
TEXT_LIMIT = 6000  # characters of a posting the extractor reads: the skills come before the benefits and legal text

# (API, board name, company)
BOARDS = [("greenhouse", b, None) for b in (
    "airbnb", "stripe", "databricks", "cloudflare", "datadog", "robinhood", "coinbase", "dropbox", "figma",
    "gitlab", "instacart", "lyft", "pinterest", "reddit", "twilio", "okta", "mongodb", "elastic", "asana",
    "discord", "duolingo", "affirm", "chime", "brex", "gusto", "samsara", "flexport", "zscaler", "squarespace",
    "anthropic", "scaleai", "nuro", "waymo", "verkada", "toast", "vercel", "sofi", "carvana",
    "spacex", "relativity", "lucidmotors", "redwoodmaterials", "astranis")] + [
    ("lever", "palantir", "Palantir"), ("lever", "spotify", "Spotify"), ("lever", "zoox", "Zoox"),
    ("lever", "hermeus", "Hermeus"),
    ("ashby", "notion", "Notion"), ("ashby", "ramp", "Ramp"), ("ashby", "openai", "OpenAI"),
    ("ashby", "linear", "Linear"), ("ashby", "snowflake", "Snowflake"),
    ("ashby", "saronic", "Saronic")]

US = re.compile(r"\b(united states|usa|u\.s\.|us)\b|, ?(" + "|".join(pipeline.STATES.values()) + r")\b|\b("
                + "|".join(pipeline.STATES) + r")\b", re.I)
OTHER_COUNTRY = re.compile(r"\b(canada|mexico|india|united kingdom|uk|ireland|germany|france|spain|japan|singapore|"
                           r"australia|brazil|netherlands|poland|israel|korea|china|emea|apac|europe)\b", re.I)
REMOTE = re.compile(r"\bremote\b", re.I)
US_WORD = re.compile(r"\b(united states|usa|u\.s\.|us)\b", re.I)
ABROAD = re.compile(r"\b(ontario|toronto|calgary|montreal|vancouver|bangalore|bengaluru|hyderabad|pune|mumbai|london|"
                    r"berlin|paris|italy|serbia|belgrade|tbilisi|tel aviv|edmonton|"
                    r"portugal|switzerland|zurich|austria|belgium|luxembourg|denmark|sweden|stockholm|"
                    r"norway|finland|estonia|warsaw|uae|dubai|abu dhabi|ksa|saudi arabia|hong kong|malaysia|thailand|"
                    r"vietnam|philippines|sydney|melbourne|new zealand|s[aã]o paulo|colombia|argentina|chile|peru|latam)\b"
                    r"|(?:^|[;|]\s*)(?!(?:us|" + "|".join(pipeline.STATES.values()) + r")-)[a-z]{2}-[a-z]", re.I)


def _place(location, offices):
    """A Greenhouse location, or the job's offices when the location names no place
    (Cloudflare's are only "Hybrid", "Distributed" or "In-Office")."""
    if offices and not re.sub(r"hybrid|distributed|in-office|[;,\s]", "", location, flags=re.I):
        return "; ".join(o["name"] for o in offices)
    return location


def companies():
    """How many companies today's live postings come from (a board can be empty or down)."""
    return len({j["company_name"] for j in postings()})


def plain_text(markup):
    """Posting HTML (Greenhouse sends it escaped once more) as plain text, one line per paragraph or bullet."""
    text = html.unescape(html.unescape(markup or ""))
    text = re.sub(r"<\s*(br|/p|/li|/h\d|/div)\s*/?>", "\n", text, flags=re.I)
    text = re.sub(r"<\s*li[^>]*>", "\n- ", text, flags=re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    return "\n".join(" ".join(line.split()) for line in text.splitlines() if line.strip())


def _board(api, board, company):
    """One board's postings as rows: job_id, title, company_name, location, url, posted, description."""
    if api == "greenhouse":
        jobs = requests.get(f"https://boards-api.greenhouse.io/v1/boards/{board}/jobs?content=true", timeout=20).json()["jobs"]
        return [{"job_id": f"gh-{board}-{j['id']}", "title": j["title"], "company_name": j.get("company_name") or board,
                 "location": _place((j.get("location") or {}).get("name", ""), j.get("offices") or []), "url": j["absolute_url"],
                 "posted": (j.get("first_published") or j.get("updated_at") or "")[:10], "description": plain_text(j["content"])}
                for j in jobs]
    if api == "lever":
        jobs = requests.get(f"https://api.lever.co/v0/postings/{board}?mode=json", timeout=20).json()
        return [{"job_id": f"lv-{board}-{j['id']}", "title": j["text"], "company_name": company,
                 "location": (j.get("categories") or {}).get("location", ""), "url": j["hostedUrl"],
                 "posted": datetime.fromtimestamp(j["createdAt"] / 1000, timezone.utc).date().isoformat(),
                 "description": "\n".join([j.get("descriptionPlain", "")] +
                                          [f'{x["text"]}\n{plain_text(x["content"])}' for x in j.get("lists", [])])}
                for j in jobs]
    jobs = requests.get(f"https://api.ashbyhq.com/posting-api/job-board/{board}", timeout=20).json()["jobs"]
    return [{"job_id": f"ab-{board}-{j['id']}", "title": j["title"], "company_name": company,
             "location": j.get("location", "") + (" (remote)" if j.get("isRemote") else ""), "url": j["jobUrl"],
             "posted": (j.get("publishedAt") or "")[:10], "description": j.get("descriptionPlain", "")}
            for j in jobs if j.get("isListed", True)]


# A pay range as postings print it: "$120,000 — $150,000", "$34.00 - $40.00", "$150K to $200K".
NUM = r"\$\s?(\d[\d,]*(?:\.\d+)?)\s?([kK])?"
PAY = re.compile(NUM + r"(?:\s*(?:USD|per year|/yr|per hour|/hour|an hour))?\s*(?:-|–|—|to)\s*" + NUM)


def pay(text):
    """The yearly pay a posting lists: the middle of the first pay range in its text, or None.
    A range under $500 is hourly and counts 2,080 hours a year. Many US postings print a range
    because pay transparency laws ask for one; about 60% of the boards' postings have one."""
    m = PAY.search(text)
    if not m:
        return None
    low, high = (float(n.replace(",", "")) * (1000 if k else 1) for n, k in (m.group(1, 2), m.group(3, 4)))
    yearly = (low + high) / 2 * (2080 if high < 500 else 1)
    return yearly if 20_000 <= yearly <= 2_000_000 else None


def in_us(location):
    """A US place or state, or "remote", with no place abroad named unless the US is named too."""
    if OTHER_COUNTRY.search(location):
        return False
    return any((US.search(place) or REMOTE.search(place)) and (US_WORD.search(place) or not ABROAD.search(place))
               for place in re.split(r"[;|]", location))  # "Berlin, DE" is not Delaware


def postings():
    """Today's US postings from every board (cached for the day, on disk and in memory).
    A board that fails is skipped. Never change the rows it returns: every user shares them."""
    return _postings(str(date.today()))


@lru_cache(1)
def _postings(day):
    path = CACHE / f"{day}.json"
    if path.exists():
        return [j for j in json.loads(path.read_text()) if in_us(j["location"])]  # a day's file from an older check

    def one(b):
        try:
            return _board(*b)
        except (requests.RequestException, ValueError, KeyError):
            return []
    with ThreadPoolExecutor(16) as pool:
        rows = [j for part in pool.map(one, BOARDS) for j in part if in_us(j["location"]) and j["description"]]
    if not rows:
        raise RuntimeError("none of the company job boards answered")
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows))
    return rows


def in_place(location, where):
    """Like pipeline.in_place, for board locations such as "Austin, Texas" or "New York, NY (HQ)"."""
    where = where.strip()
    code = pipeline.STATES.get(where.lower(), where.upper() if len(where) == 2 else None)
    if code:
        name = next((n for n, c in pipeline.STATES.items() if c == code), "")
        return bool(re.search(rf", ?{code}\b|\b{name}\b", location, re.I))
    return where.lower() in location.lower()


def _mentions(text, skills):
    """The person's skills a posting's text names, matched as whole words (a cheap first cut before the LLM)."""
    low = text.lower()
    return {s for s in skills if len(s) > 2 and re.search(rf"(?<![\w.+#]){re.escape(s.lower())}(?![\w+#])", low)}


# Apprentice and "Summer 2027 Graduates" titles are full time jobs, so "summer" alone is not enough.
INTERN = re.compile(r"\bintern(ship)?s?\b|\bco-?op\b|\bstudent worker\b|\bsummer (analyst|associate)", re.I)
YEARS = re.compile(r"(\d{1,2})\s*\+?(?:\s*(?:-|–|to)\s*\d{1,2})?\s*\+?\s*(?:years?|yrs?)\b[^.\n]{0,60}?\bexperience", re.I)
LEVEL = re.compile(r"\b(?:(principal|director|head|vp)|(staff)|(lead|manager)|(senior|sr))\b", re.I)


def years_asked(job):
    """The years of experience a posting asks for, or None when it does not say.
    It takes the first "N years ... experience" in the text, else a guess from the level word in
    the title (senior 5, lead 6, staff 8, principal 10)."""
    m = YEARS.search(job["description"][:TEXT_LIMIT])
    if m:
        return int(m[1])
    m = LEVEL.search(job["title"])
    return m and (10, 8, 6, 5)[m.lastindex - 1]


def wanted(job, kind="", years=None):
    """True if a posting is the kind of job the person looks for. kind: "internship" keeps only
    internships and "full time" leaves them out. years: the most years of experience the person
    has; a posting that asks for more is left out, one that names no number stays."""
    if kind and bool(INTERN.search(job["title"])) != (kind == "internship"):
        return False
    return years is None or (years_asked(job) or 0) <= years


def candidates(skills, roles, k, where="", per_company=0, kind="", years=None):
    """The k live postings to read or count, taken from each role in turn so that a role with
    thousands of postings ("software engineer") does not crowd out one with ten ("data analyst").
    Within a role, the postings whose text is closest to the person's skills come first (TF-IDF
    cosine: a rare skill such as "SAP" counts for more than "hardware", and a long posting gets
    no head start). The same title at one company in several cities counts once.
    roles: role words such as "data engineer"; a title must contain every word of one.
    per_company: the most postings to take from one company, 0 for no limit.
    kind and years: the job type and experience the person chose (see `wanted`)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    query = " ".join(f"{s} {pipeline.shown_name(s)}" for s in sorted(skills))
    ranked = []
    for r in roles:
        rows = list({(j["company_name"], j["title"].strip()): j for j in postings()
                     if pipeline.has_role(j["title"], r) and (not where or in_place(j["location"], where))
                     and wanted(j, kind, years)}.values())
        if rows:
            texts = [j["title"] + " " + j["description"][:TEXT_LIMIT] for j in rows]
            vec = TfidfVectorizer(sublinear_tf=True).fit(texts)
            close = (vec.transform(texts) @ vec.transform([query]).T).toarray().ravel()
            ranked.append([j for _, j in sorted(zip(close, rows), key=lambda x: -x[0])])
    picked, seen, per = [], set(), {}
    for j in (j for turn in zip_longest(*ranked) for j in turn if j):
        if j["job_id"] not in seen and (not per_company or per.get(j["company_name"], 0) < per_company):
            seen.add(j["job_id"])
            per[j["company_name"]] = per.get(j["company_name"], 0) + 1
            picked.append({**j, "mentions": _mentions(j["description"][:TEXT_LIMIT], skills), "pay": pay(j["description"])})
        if len(picked) == k:
            break
    return picked


# Reading a posting takes the API about 8 seconds, so each posting is read once, in the
# background, and every answer that needs it waits on the same reading.
_POOL, _reading, _lock = ThreadPoolExecutor(4), {}, threading.Lock()


MAIN = ('This is a job posting and the skills found in it. Reply with JSON only: {"skills": [...]}, the skills '
        'this job mainly needs, most needed first and at most 12, copied exactly from the given list. Keep the '
        'named languages, frameworks, tools, platforms and methods the posting says the person must know. Leave '
        'out general words (such as "documentation", "performance", "mentorship"), duties, and tools named only '
        'as one example among several.')


def _main(text, names):
    """The (at most 12) skills a posting mainly needs, picked by the LLM from the names the extractor
    found in its sentences. A long posting names 40 to 60 skills and most are general words
    ("mentorship", "tuning"), which made every match look low. No usable answer: every skill counts."""
    from extraction import llm
    try:
        picked = llm.chat_json(MAIN, f"Posting:\n{text}\n\nSkills found: {json.dumps(names)}").get("skills", [])
    except Exception:
        picked = []
    return set([s for s in picked if s in names][:12]) or set(names)


def _read(job_id, text):
    try:
        rows = pipeline.same_names(pipeline.extract_llm(text, "job", seconds=120))
        main = _main(text, list(dict.fromkeys(r["skill"] for r in rows)))
        return [{**r, "main": r["skill"] in main} for r in rows]
    except Exception:
        with _lock:
            _reading.pop(job_id, None)  # a later question tries this posting again
        return []


def start_reading(jobs):
    """Starts reading the postings' skills in the background (the first one first) and returns the readings."""
    with _lock:
        return [_reading.get(j["job_id"]) or _reading.setdefault(
            j["job_id"], _POOL.submit(_read, j["job_id"], j["description"][:TEXT_LIMIT])) for j in jobs]


def read_skills(jobs, seconds=90):
    """Each posting's skills, read by the LLM with the quote check: adds `rows` (one per skill and
    sentence) to each posting. A posting not read within `seconds` gets no rows (its reading goes on)."""
    futures = start_reading(jobs)
    wait(futures, timeout=seconds)
    for j, f in zip(jobs, futures):
        j["rows"] = f.result() if f.done() else []
    return jobs


def compare(jobs, skills):
    """Adds `shared` and `missing` to each read posting: the skills it mainly needs (see _main)
    that the person has and lacks."""
    for j in jobs:
        wanted = list(dict.fromkeys(r["skill"] for r in j.get("rows", []) if r.get("main", True)))
        j["shared"] = [s for s in wanted if s in skills]
        j["missing"] = [s for s in wanted if s not in skills]
    return jobs


def skills_to_learn(jobs, skills, k=8):
    """Over the read postings: the skills the person lacks, most asked for first, as pipeline.skills_to_learn
    rows. pay: the median yearly pay of the postings asking for the skill that list one (at least 2), else ""."""
    flags = {r["skill"]: r for r in pipeline.read("skills_vocab.csv")}
    count, pays = {}, {}
    for j in jobs:
        for s in j.get("missing", []):
            count[s] = count.get(s, 0) + 1
            if j.get("pay"):
                pays.setdefault(s, []).append(j["pay"])
    read = sum(1 for j in jobs if j.get("rows"))
    top = sorted(count.items(), key=lambda x: -x[1])[:k]
    return [{"skill": s, "postings": n, "of": read, "hot": flags.get(s, {}).get("hot", ""),
             "in_demand": flags.get(s, {}).get("in_demand", ""),
             "pay": round(median(pays[s]), -3) if len(pays.get(s, [])) >= 2 else ""} for s, n in top if n > 1 or read < 4]


if __name__ == "__main__":
    t = time.time()
    rows = postings()
    by = {}
    for j in rows:
        by[j["company_name"]] = by.get(j["company_name"], 0) + 1
    print(f"{len(rows)} US postings from {len(by)} companies in {time.time() - t:.1f} s")
    print(", ".join(f"{c} {n}" for c, n in sorted(by.items(), key=lambda x: -x[1])))
    assert in_place("Austin, Texas", "TX") and in_place("Austin, TX", "texas") and not in_place("Austin, TX", "CA")
    assert in_us("Remote - USA") and in_us("New York, NY") and not in_us("London, United Kingdom")
    assert in_us("San Francisco (remote)") and in_us("US-CA-Menlo Park (remote)") and not in_us("Remote - Estonia")
    assert not in_us("Berlin, DE") and not in_us("Bengaluru, IN") and not in_us("Tbilisi, Georgia")
    assert not in_us("Remote - Serbia") and in_us("US-CA-Dublin") and in_us("Plainfield, IN")
    assert in_us("Amsterdam, NH") and in_us("Denver, CO - Hybrid; Toronto, Ontario - Remote") and in_us("NY-New York")
    assert not in_us("IN-Pune (remote)") and not in_us("São Paulo (remote)") and in_us("Amsterdam, NH")
    assert _mentions("We use Python, SQL and C++.", {"Python", "SQL", "Java"}) == {"Python", "SQL"}
    assert pay("The range is $120,000 — $150,000 USD.") == 135_000 and pay("$34.00 - $40.00 per hour") == 76_960
    job = {"rows": [{"skill": "Python", "main": True}, {"skill": "mentorship", "main": False}, {"skill": "Go", "main": True}]}
    assert (compare([job], {"Python"})[0]["shared"], job["missing"]) == (["Python"], ["Go"])
    assert pay("$150K to $200K") == 175_000 and pay("We raised $5M - $10M") is None and pay("no pay here") is None
    intern = {"title": "Software Engineer, Intern (Summer)", "description": "You are working toward a degree."}
    senior = {"title": "Senior Data Engineer", "description": "We ask for 5+ years of data engineering experience."}
    assert years_asked(senior) == 5 and years_asked(intern) is None
    assert years_asked({"title": "Staff Engineer", "description": "Join us."}) == 8
    assert wanted(intern, "internship", 1) and not wanted(intern, "full time") and not wanted(senior, "internship")
    assert not wanted({"title": "Contract Student Worker - Software Engineer", "description": ""}, "full time")
    assert wanted({"title": "Summer Analyst 2027", "description": ""}, "internship")
    assert _place("Hybrid", [{"name": "Austin, TX"}]) == "Austin, TX" and _place("Austin, TX", [{"name": "x"}]) == "Austin, TX"
    assert wanted(senior, "full time", 5) and not wanted(senior, "full time", 2) and wanted(senior)
    print("checks pass")
