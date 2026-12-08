"""The TraceHire page: upload a resume, then chat. Run from the repo root:

    streamlit run CODE/app.py

The answers need OPENAI_API_KEY in .env (copy .env.example).
The opening page also offers the dataset's resumes as samples, for trying the chat without a resume.
"""
import os
import re
import threading
from datetime import date
from html import escape

import pandas as pd
import streamlit as st

import agents
import live_jobs
import pipeline

# Uploaded resumes are read by the model that made skills_llm.csv, on the team's API,
# unless .env sets these two (agents has loaded .env by now).
os.environ.setdefault("EXTRACTION_BASE_URL", os.getenv("OPENAI_BASE_URL", "https://openai.rc.asu.edu/v1"))
os.environ.setdefault("EXTRACTION_MODEL", agents.MODEL)

DEMO_RESUMES = ["83816738", "26746496", "22890839"]  # listed first among the samples
# A question about jobs is answered after these two choices, so the postings are the person's kind of job.
KINDS = ["Internship", "Full time"]
YEARS = {"Less than 1 year": 1, "1 to 2 years": 2, "3 to 5 years": 5, "6 to 9 years": 9, "10 years or more": 99}
BEFORE = "Before I look, are you after an internship or a full time job?"
STARTERS = ["Which jobs fit me best?", "What should I learn next?", "How can I improve my resume?",
            "Which companies hire people like me?", "Tell me about the company in my top match"]
AGENT = {"match": "job matching", "advice": "skill advice", "network": "network",
         "company": "company research", "fit": "job description", "data": "job database", "resume": "resume"}
SOURCE_KIND = {"S": "From your resume", "J": "From live job postings", "A": "From counts over live postings for your roles",
               "C": "About the company", "P": "From the job description you pasted",
               "W": "From a web search (check these yourself)",
               "D": "From a query on our job database"}
SOURCE_COUNT = {"S": "lines of your resume", "J": "job postings", "A": "posting counts", "C": "company facts",
                "P": "lines of the job description", "W": "web results",
                "D": "database query"}
COMPARE_HEIGHT = 800  # pixels, both cards of a side by side answer

st.set_page_config(page_title="TraceHire", layout="wide")
# The page colours (background, text, buttons) are in .streamlit/config.toml. LOOK holds the
# rest of the palette for our own markup: light is the cream page, dark the pine green one.
LOOKS = {
    "light": {"strong": "#204242", "accent": "#AF5B46", "soft": "rgba(52, 21, 21, 0.68)",
              "line": "#A9BBBC", "track": "rgba(169, 187, 188, 0.45)",
              "panel": "#FAF8EE", "bubble": "#204242", "ink": "#F2EFE1"},
    "dark": {"strong": "#F9C982", "accent": "#F9C982", "soft": "#A9BBBC",
             "line": "rgba(169, 187, 188, 0.4)", "track": "rgba(242, 239, 225, 0.16)",
             "panel": "rgba(242, 239, 225, 0.08)", "bubble": "#F9C982", "ink": "#341515"},
}
LOOK = LOOKS.get(st.get_option("theme.base"), LOOKS["light"])
# A chat: your questions sit on the right in a dark bubble, TraceHire's answers on the left on a
# lighter panel. A sentence quoted from a document is set in a serif face, and the words that
# named a skill are marked like a highlighter.
st.markdown("""<style>
@import url("https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,400&display=swap");
:root { LOOK }
.block-container, [data-testid="stBottomBlockContainer"] { max-width: 1200px; }
.block-container { padding-top: 3rem; }
.brand.small { font-size: 1.6rem; }
.brand { font-size: 6rem; font-weight: 700; letter-spacing: -0.04em; line-height: 1; color: var(--strong); }
.tagline { color: var(--accent); font-size: 1.5rem; line-height: 1.3; margin: 1rem 0 2.2rem; }
[data-testid="stTab"] p { font-size: 1.2rem; }
[data-testid="stTab"] { padding: 0.2rem 0.3rem 0.6rem; margin-right: 1.2rem; }
[data-testid="stTabPanel"] { padding-top: 1.4rem; }
[data-testid="stFileUploaderDropzone"] { padding: 2.6rem 1.6rem; }
[data-testid="stChatMessage"] h1, [data-testid="stChatMessage"] h2, [data-testid="stChatMessage"] h3 {
  font-size: 1.05rem; letter-spacing: 0; padding: 0.4rem 0 0.1rem; }
[data-testid="stChatMessage"] { background: transparent; padding: 0.35rem 0; gap: 0; }
[data-testid="stChatMessageAvatarCustom"] { display: none; }
[class*="st-key-ask-"] [data-testid="stChatMessage"] { justify-content: flex-end; }
[class*="st-key-ask-"] [data-testid="stChatMessageContent"] { flex: 0 1 auto; width: auto; max-width: 75%;
  margin: 0 0 0 auto; background: var(--bubble); padding: 0.55rem 1rem; border-radius: 18px 18px 4px 18px; }
[class*="st-key-ask-"] [data-testid="stChatMessageContent"] p { color: var(--ink); }
[class*="st-key-reply-"] [data-testid="stChatMessageContent"] { background: var(--panel); padding: 0.9rem 1.2rem 0.7rem;
  border-radius: 18px 18px 18px 4px; }
.st-key-reply-hello [data-testid="stChatMessageContent"] { flex: 0 1 auto; width: auto; max-width: 85%; margin: 0 auto 0 0; }
.job a { color: var(--accent); }
/* Inside an answer, the button that opens its sources is a quiet line of text. */
[class*="st-key-reply-"] [data-testid="stPopover"] button { border: 0; background: none; padding: 0; min-height: 0;
  font-weight: 500; }
[class*="st-key-reply-"] [data-testid="stPopover"] button p { font-size: 0.85rem; }
.st-key-starters-small { margin-top: 1rem; }
.st-key-starters-small button { min-height: 0; padding: 0.15rem 0.7rem; }
.st-key-starters-small button p { font-size: 0.82rem; }
/* Buttons that open something (your skills, an answer's sources) carry the accent. */
[data-testid="stPopover"] button { border-color: var(--accent); color: var(--accent); font-weight: 600; }
/* Every list inside an answer (jobs, skills to learn, evidence) shares one rhythm: a hairline, then the row. */
.evidence, .job, .learn { border-top: 1px solid var(--line); padding: 0.75rem 0; }
.evidence { display: grid; gap: 0.2rem 1.5rem; grid-template-columns: minmax(8rem, 13rem) 1fr; }
.source { padding-bottom: 0.8rem; }
.job-head { display: flex; justify-content: space-between; align-items: baseline; gap: 1rem; }
.job p { margin: 0.25rem 0 0; }
.job:first-child, .learn:first-child { border-top: 0; padding-top: 0.2rem; }
.skill { font-weight: 600; }
.pill { white-space: nowrap; font-size: 0.85rem; background: #F9C982; color: #341515; border-radius: 99px;
  padding: 0.15rem 0.75rem; }
.count, .kind, .evidence summary { color: var(--soft); font-size: 0.9rem; }
.learn { display: grid; grid-template-columns: minmax(6rem, 11rem) 1fr 6.5rem; gap: 1rem; align-items: center;
  padding: 0.55rem 0; }
.learn.narrow { grid-template-columns: 1fr auto; gap: 0.35rem 1rem; }
.learn.narrow .track { grid-column: 1 / -1; grid-row: 2; }
.track { height: 0.5rem; background: var(--track); border-radius: 99px; overflow: hidden; }
.fill { height: 100%; background: var(--strong); border-radius: 99px; }
.n { text-align: right; color: var(--soft); font-size: 0.9rem; font-variant-numeric: tabular-nums; }
.hot { font-size: 0.75rem; font-weight: 400; color: var(--accent); border: 1px solid var(--accent);
  border-radius: 4px; padding: 0 0.3rem; margin-left: 0.4rem; vertical-align: 0.1em; }
/* The two sides of a compared answer: a name over a rule, and no frame. */
.side { display: flex; justify-content: space-between; align-items: baseline; gap: 1rem;
  border-bottom: 2px solid var(--line); padding-bottom: 0.5rem; }
.side b { font-size: 1.3rem; }
.side span { color: var(--soft); font-size: 0.9rem; }
.side.ours { border-bottom-color: var(--accent); }
.side.ours b { color: var(--accent); }
.quote { font-family: "Newsreader", Georgia, serif; font-size: 1.06rem; line-height: 1.5; margin: 0 0 0.3rem; max-width: 70ch; }
.fact { margin: 0; max-width: 75ch; }
mark { background: #F9C982; color: #341515; padding: 0.05em 0.2em; border-radius: 3px; }
.evidence summary { cursor: pointer; margin-bottom: 0.3rem; }
[data-testid="stPopoverBody"] { min-width: min(44rem, 92vw); }
[data-testid="stDialog"] [data-testid="stElementToolbar"] { display: none; }
[data-testid="stDialog"] [data-testid="stFullScreenFrame"] { overflow-x: auto; }  /* a wide dot plot scrolls instead of being cut off */
@media (max-width: 640px) { .evidence { grid-template-columns: 1fr; } .learn { grid-template-columns: 1fr 1fr 5rem; } }
</style>""".replace("LOOK", " ".join(f"--{k}: {v};" for k, v in LOOK.items())), unsafe_allow_html=True)



def read_upload(file):
    if file.name.lower().endswith(".pdf"):
        from pypdf import PdfReader
        return "\n".join(page.extract_text() or "" for page in PdfReader(file).pages)
    return file.read().decode("utf-8", errors="replace")


def skills_for(resume_id, text):
    """Skill rows for a resume, and a note for the person when the reading fell short.
    A test resume's rows are already in the skills file. An uploaded resume is read by the
    LLM, and by the word matcher when the model has no key, is down or is too slow."""
    if resume_id:
        rows = [r for r in pipeline.read(pipeline.SKILLS_FILE) if r["doc_id"] == resume_id]
        if rows:
            return rows, ""
    if os.getenv("OPENAI_API_KEY"):
        try:
            return pipeline.extract_llm(text, "resume"), ""
        except Exception:
            pass  # no full answer in time: fall through to the word matcher
    return pipeline.extract_skills(text, extractor="lexicon"), (
        "The language model did not answer in time, so your resume was read with a simple word list. "
        "Some of your skills may be missing. Choose Change resume to try again.")


def load_resume(name, text, resume_id=None):
    with st.spinner("Reading your resume. A long one can take half a minute."):
        rows, note = skills_for(resume_id, text)
    # Certifications (skill_class = cert) are listed apart and are not skills, so they stay
    # out of the matching, the advice and the agents' sources. same_names leaves them out
    # and gives every skill the name the job postings use for it.
    try:
        hello = "" if resume_id else agents.first_name(text)  # the dataset's resumes carry no names
    except Exception:
        hello = ""
    st.session_state["resume"] = {"name": name, "text": text, "note": note, "hello": hello,
                                  "rows": pipeline.same_names(rows),
                                  "certs": [r for r in rows if r.get("skill_class") == "cert"]}
    st.session_state["chat"] = []
    st.session_state.pop("waiting", None)
    # Start reading the live postings for this resume's roles while the person picks a question.
    threading.Thread(target=agents.warm, args=({r["skill"] for r in pipeline.same_names(rows)},), daemon=True).start()



def marked(sentence, spans):
    """The sentence as HTML with every span marked. The text comes from a resume or a
    posting, so each piece is escaped before it goes on the page."""
    spans = sorted({s for s in spans if s}, key=len, reverse=True)
    if not spans:
        return escape(sentence)
    out, last = [], 0
    for m in re.finditer("|".join(map(re.escape, spans)), sentence):
        out += [escape(sentence[last:m.start()]), f"<mark>{escape(m[0])}</mark>"]
        last = m.end()
    return "".join(out) + escape(sentence[last:])


def evidence_list(rows):
    """Every skill once, with the sentences it came from. The first is shown; the rest open on a click."""
    by_skill = {}
    for r in rows:
        by_skill.setdefault(r["skill"], []).append(r)
    parts = []
    for skill, found_in in by_skill.items():
        quotes = [f'<p class="quote">{marked(r["sentence"], [r["span"]])}</p>' for r in found_in]
        more = len(quotes) - 1
        rest = (f'<details><summary>{more} more {"sentence" if more == 1 else "sentences"}</summary>'
                f'{"".join(quotes[1:])}</details>') if more else ""
        parts.append(f'<div class="evidence"><div class="skill">{escape(skill)}</div>'
                     f'<div>{quotes[0]}{rest}</div></div>')
    st.html("".join(parts))


def evidence_box(message, rows, note=""):
    """A small line that opens the sources an answer cites, grouped by where they come from, under
    a note on which agent answered. The box scrolls, so a long list never pushes the chat down."""
    spans, groups = {}, {}
    for r in rows:
        spans.setdefault(r["sentence"][:300], []).append(r["span"])
    for key in message["cited"]:
        text = message["sources"][key]
        quoted = re.fullmatch(r'"(.*)" \(names: .*\)', text, re.S)
        groups.setdefault(key[0], []).append(
            f'<p class="quote">{marked(quoted[1], spans.get(quoted[1], []))}</p>' if quoted
            else f'<p class="fact">{escape(to_you(text))}</p>')
    n = len(message["cited"])
    with st.popover(f"{n} source{'s' if n > 1 else ''}"):
        if note:
            st.caption(note)
        with st.container(height=360):
            st.html("".join(f'<div class="source"><div class="kind">{SOURCE_KIND[k]}</div>{"".join(groups[k])}</div>'
                            for k in "SJACPWD" if k in groups))


def plain(text):
    return text.replace("$", "\\$")  # Streamlit would read $...$ as a formula


def readable(text):
    """The answer without the agents' citation codes. The evidence box shows the sources instead."""
    return plain(agents.shown(text))


def to_you(source):
    """A posting source as the person reads it. The agents' sources say "the person"."""
    return (source.replace("Shares with the person:", "You share:")
            .replace("Asks for that the person lacks:", "It also asks for:"))


def named_in(text, skills, k=3):
    """The skills an answer names, so the bars beside it show the same ones. The top k if it names none."""
    def named(s):
        return any(re.search(rf"(?<![\w.]){re.escape(n.lower())}(?![\w.])", text.lower())
                   for n in {short(s["skill"]), s["skill"]})
    return ([s for s in skills if named(s)] or skills)[:k]


def opening(text, limit=1100):
    """A long answer cut at a line break: the first lines, up to about `limit` characters, and
    the rest. The plain LLM writes far more than fits beside TraceHire's answer."""
    lines, start = text.split("\n"), []
    while lines and (not start or len("\n".join(start + lines[:1])) <= limit):
        start.append(lines.pop(0))
    return "\n".join(start), "\n".join(lines).strip()


def short(skill):
    """The everyday name of a skill: "Structured query language SQL" is shown as "SQL"."""
    return pipeline.shown_name(skill)


def when(day):
    """A posting's date as people say it: "Oct 29", with the year when it is not this one."""
    try:
        d = date.fromisoformat(day)
    except ValueError:
        return ""
    return f"{d:%b} {d.day}" + (f", {d.year}" if d.year != date.today().year else "")


def job_rows(jobs):
    """Live postings as rows, each with the skills the person has and lacks for it and a link to apply.
    Every field comes from a company's job board, so each one is escaped."""
    parts = []
    for job in jobs:
        about = [f'{job["company_name"] or "Company not named"}, {job["location"]}']
        about += [f'Posted {when(job["posted"])}'] if when(job.get("posted", "")) else []
        about += [f'About ${job["pay"] / 1000:.0f}k a year'] if job.get("pay") else []
        apply = (f' <a href="{escape(job["url"])}" target="_blank" rel="noopener">Apply</a>'
                 if job.get("url", "").startswith("https://") else "")
        asked, shared = len(job["shared"]) + len(job["missing"]), [short(s) for s in job["shared"]]
        more = f" and {len(shared) - 6} more" if len(shared) > 6 else ""
        lacks = (f'<p class="fact kind">Not in your resume: {escape(", ".join(short(s) for s in job["missing"][:6]))}</p>'
                 if job["missing"] else "")
        parts.append(f'<div class="job"><div class="job-head"><span class="skill">{escape(job["title"])}</span>'
                     f'<span class="pill">{len(job["shared"])} of {asked} main skills</span></div>'
                     f'<div class="kind">{escape(". ".join(about))}.{apply}</div>'
                     f'<p class="fact">You have: {escape(", ".join(shared[:6])) or "none of them"}{more}</p>{lacks}</div>')
    return "".join(parts)


def learn_rows(skills, narrow=False):
    """Skills to learn as rows with a bar: how many of the closest postings ask for each, and the
    median yearly pay they list. narrow: the bar goes under the name, for the half-width compare card."""
    most = max((s["postings"] for s in skills), default=1)

    def row(s):
        hot = "<span class=hot>hot</span>" if s["hot"] == "Y" and not narrow else ""
        pay = f'<br>${s["pay"] / 1000:.0f}k pay' if s.get("pay") else ""
        return (f'<div class="learn{" narrow" if narrow else ""}"><div class="skill">{escape(short(s["skill"]))}{hot}</div>'
                f'<div class="track"><div class="fill" style="width:{100 * s["postings"] / most:.0f}%"></div></div>'
                f'<div class="n">{s["postings"]} of {s.get("of", 100)}{pay}</div></div>')
    return "".join(row(s) for s in skills)



def asked(question):
    """A pasted job description is shown as its first words, not in full."""
    if len(question) <= agents.PASTED:
        return question
    return question[:160].rsplit(" ", 1)[0] + " ... (job description pasted)"


def ask(question, resume, compare, looking=None, route=""):
    """looking: the job type and years of experience the person chose. route: the agent, when already known."""
    message = {"question": question, "looking": looking}
    try:
        state = agents.run(question, resume["text"], resume["rows"], looking, route)
        message.update({k: state.get(k, []) for k in ("text", "cited", "sources", "route", "dropped", "fit",
                                                       "roles", "jobs", "learn", "companies")})
        message["filters"] = state.get("filters") or {}
    except Exception as e:  # network, key or API errors: show them, don't crash the page
        message["error"] = ("the language model service (ASU's AI API) is not reachable right now. Try again in a few minutes."
                            if "timed out" in str(e).lower() or "connect" in str(e).lower() else str(e))
    if compare:
        try:
            message["baseline"] = agents.answer_baseline(question, resume["text"])
        except Exception as e:
            message["baseline"] = f"The plain LLM could not answer: {e}"
    return message


@st.dialog("Why each job fits you", width="large")
def rank_dialog(jobs, rows, key):
    """The dot plot (CODE/ranking.py): the jobs of one answer against the skills they ask for."""
    import ranking
    st.caption("Each row is a job from this answer, the best fit first. The columns are the skills these jobs ask for "
               "most, easier ones first where we can tell. An empty circle means the job does not ask for that skill.")
    you = {}
    for r in rows:
        you.setdefault(r["skill"], []).append(r["sentence"])
    ranking.chart([(f'{j["title"]}, {j["company_name"]}', j["shared"] + j["missing"]) for j in jobs], you, key=f"rank-{key}")


def show_answer(m, rows, side_by_side=False, key=""):
    """One answer. side_by_side: it sits in the narrower compare card, so its lists are shorter."""
    if "error" in m:
        st.error(f'TraceHire could not answer: {m["error"]}')
        return
    f = {"where": "", "role": "", **(m.get("filters") or {})}
    within = (" for " + " or ".join(f'"{r}"' for r in m.get("roles") or []) + " roles" if m.get("roles") else "") + \
        (f' in {f["where"]}' if f["where"] else "")
    st.markdown(readable(m["text"]))
    if m["route"] == "match" and (jobs := m.get("jobs")):
        st.html(job_rows(jobs[:3]))
        if jobs[3:] and not side_by_side:
            with st.expander(f"{len(jobs) - 3} more postings"):
                st.html(job_rows(jobs[3:]))
    if m["route"] == "match" and not side_by_side:
        with st.container(horizontal=True):
            if m.get("jobs") and st.button("Compare these jobs skill by skill", key=f"rank-open-{key}"):
                rank_dialog(m["jobs"], rows, key)
            if m.get("looking") and st.button("Change job type or experience", key=f"looking-{key}"):
                st.session_state["resume"].pop("looking", None)  # the same question is asked again, after new choices
                st.session_state["waiting"] = m["question"]
                st.rerun()
    if m["route"] == "advice" and (learn := m.get("learn")):
        if side_by_side:
            st.caption(f"How many of the live postings{within} ask for it")
            st.html(learn_rows(named_in(m["text"], learn), narrow=True))
        else:
            st.caption(f"How many of the {learn[0]['of']} live postings closest to you ask for each skill, "
                       "with the median yearly pay those postings print.")
            st.html(learn_rows(learn))
    if m["route"] == "network" and (companies := m.get("companies")) and not side_by_side:
        st.html("".join(
            f'<div class="job"><div class="job-head"><span class="skill">{escape(c["name"])}</span>'
            f'<span class="pill">{c["postings"]} postings</span></div>'
            f'<div class="kind">{escape("; ".join(c["titles"]))}</div>'
            f'<p class="fact">Skills you share: {escape(", ".join(short(x) for x in c["shared"]))}</p></div>'
            for c in companies))
    if m["route"] == "fit" and m.get("fit"):
        have, lack = m["fit"]["have"], m["fit"]["lack"]
        st.caption(f"You show {len(have)} of the {len(have) + len(lack)} skills this job description asks for")
        st.markdown(f'**You have:** {", ".join(short(s) for s in have) or "none of them"}  \n'
                    f'**Not in your resume:** {", ".join(short(s) for s in lack) or "nothing"}')
    if m["sources"] and not m["cited"]:
        st.warning("This answer cites no sources, so it cannot be checked.")
    # "other" (a greeting or an off-topic question) is answered by no agent
    note = f'Answered by the {AGENT[m["route"]]} agent.' if m["route"] in AGENT else ""
    if note and m["dropped"]:
        note += f' {len(m["dropped"])} citations pointed to no source and were removed.'
    if m["cited"]:
        evidence_box(m, rows, note)
    elif note and not side_by_side:
        st.caption(note)


def show(m, rows, n):
    """One question and its answer. n numbers the message, to name its two compare cards."""
    st.container(key=f"ask-{n}").chat_message("user", avatar=":material/person:").markdown(plain(asked(m["question"])))
    if m.get("chose"):  # the two choices this job question was answered with
        st.container(key=f"reply-before-{n}").chat_message("assistant", avatar=":material/fact_check:").markdown(BEFORE)
        st.container(key=f"ask-chose-{n}").chat_message("user", avatar=":material/person:").markdown(m["chose"])
    # A compared answer is two columns under their own headings, so it gets no bubble.
    with st.container(key=f"{'both' if 'baseline' in m else 'reply'}-{n}").chat_message("assistant", avatar=":material/fact_check:"):
        if "baseline" not in m:
            show_answer(m, rows, key=n)
            return
        # Two columns of one height, so the answers sit level whatever their length. Each scrolls.
        theirs, ours = st.columns(2, gap="large")
        with theirs.container(border=False, height=COMPARE_HEIGHT, key=f"side-plain-{n}"):
            st.html('<div class="side"><b>Plain LLM</b><span>No sources to check</span></div>')
            start, rest = opening(plain(m["baseline"]))
            st.markdown(start)
            if rest:
                with st.expander("Read the rest of this answer"):
                    st.markdown(rest)
        with ours.container(border=False, height=COMPARE_HEIGHT, key=f"side-ours-{n}"):
            st.html('<div class="side ours"><b>TraceHire</b><span>Every claim has a source</span></div>')
            show_answer(m, rows, side_by_side=True)


resume = st.session_state.get("resume")
if resume:
    st.html('<div class="brand small">TraceHire</div>')
else:
    # The opening page: the name, one line, and one way in at a time.
    st.markdown('<style>.block-container { max-width: 1000px; padding-top: 12vh; }</style>', unsafe_allow_html=True)
    st.html('<div class="brand">TraceHire</div>'
            '<div class="tagline">A LinkedIn Assistant whose every claim points back to evidence</div>')
    tabs = st.tabs(["Upload your resume", "Paste the text", "Try a sample resume"])
    with tabs[0]:
        file = st.file_uploader("Your resume, as a PDF or a text file", type=["pdf", "txt"], label_visibility="collapsed")
        if file:
            text = read_upload(file)
            if text.strip():
                load_resume(file.name, text)
                st.rerun()
            st.error("We could not read any text in that file. It may be a scanned image. Paste the text instead.")
    with tabs[1]:
        pasted = st.text_area("The text of your resume", height=220, label_visibility="collapsed",
                              placeholder="Paste the text of your resume here")
        if st.button("Use this text", type="primary", disabled=not pasted.strip()):
            load_resume("Pasted resume", pasted)
            st.rerun()
    with tabs[2]:
        tests = {r["resume_id"]: r for r in pipeline.read("resumes.csv")}
        order = [i for i in DEMO_RESUMES if i in tests] + [i for i in tests if i not in DEMO_RESUMES]
        pick, go = st.columns([3, 1], vertical_alignment="bottom")
        picked = pick.selectbox("A resume from the dataset", order, label_visibility="collapsed",
                                format_func=lambda i: f'{tests[i]["category"].replace("-", " ").title()} resume {i}')
        if go.button("Load it", type="primary", width="stretch"):
            load_resume(f"Sample resume {picked}", tests[picked]["text"], picked)
            st.rerun()
    st.caption("Your resume is read by the language model at ASU. This computer keeps that reading, "
               "so the same resume loads faster next time.")
    st.stop()

rows, chat = resume["rows"], st.session_state["chat"]
skills = len({r["skill"] for r in rows})
# One slim row for the resume: its name, a small button that opens what was read in it, and a way to change it.
about, read, change = st.columns([4, 1.8, 1.8], vertical_alignment="center")
about.markdown(f'**{resume["name"]}**')
if rows:
    with read.popover(f"{skills} skills found", width="stretch"):
        st.caption("Every skill we read in your resume, next to the sentence it came from")
        with st.container(height=420):
            evidence_list(rows)
            if resume["certs"]:
                st.markdown("**Certifications**, listed apart and not counted as skills")
                evidence_list(resume["certs"])
if change.button("Change resume", width="stretch"):
    del st.session_state["resume"]
    st.session_state.pop("waiting", None)
    st.rerun()
if resume["note"]:
    st.info(resume["note"])
if not rows:
    st.warning("We found no skills we recognise in this resume, so the answers will have little to go on.")
compare = st.toggle("Compare with a plain LLM", help="Shows the same question answered by the language model "
                    "alone, with no evidence, next to TraceHire's answer.")

if compare or any("baseline" in m for m in chat):  # two answers side by side need the full width
    st.markdown('<style>.block-container, [data-testid="stBottomBlockContainer"] { max-width: 1320px; }</style>',
                unsafe_allow_html=True)
hi = f'Hi {resume["hello"]}!' if resume.get("hello") else "Hi!"
st.container(key="reply-hello").chat_message("assistant", avatar=":material/fact_check:").markdown(
    f"{hi} I read your resume and found {skills} skills in it. Ask me which jobs fit you, what to learn next, "
    "or about a company.")
for n, message in enumerate(chat):
    show(message, rows, n)

waiting = st.session_state.get("waiting")
if waiting:  # a question about jobs: the person picks the job type and their experience before any posting shows
    st.container(key="ask-wait").chat_message("user", avatar=":material/person:").markdown(plain(asked(waiting)))
    with st.container(key="reply-wait").chat_message("assistant", avatar=":material/fact_check:"):
        st.markdown(BEFORE)
        kind = st.pills("Job type", KINDS, key="want-kind")
        # Years of experience matter for a full time job only, so they are asked after that choice.
        years = st.pills("How many years of work experience do you have?", list(YEARS), key="want-years") if kind == "Full time" else None
        if kind == "Internship" or years:  # start reading these postings while the button waits
            choice = {"kind": kind.lower(), **({"years": YEARS[years]} if years else {})}
            threading.Thread(target=agents.warm, args=({r["skill"] for r in resume["rows"]}, choice), daemon=True).start()
        if st.button("Find jobs", type="primary", disabled=not (kind == "Internship" or years)):
            resume["looking"] = {"kind": kind.lower(), **({"years": YEARS[years]} if years else {})}
            with st.spinner("Reading today's postings for you. This can take a minute."):
                message = ask(waiting, resume, compare, resume["looking"], "match")
            chat.append({**message, "chose": f"{kind}, {years.lower()} of experience" if years else kind})
            del st.session_state["waiting"]
            st.rerun()

# The starter questions stay after the first answer, smaller, without the ones already asked. A new key
# each turn gives a fresh widget; the old one would stay selected and ask its question again.
left = [s for s in STARTERS if s not in {m["question"] for m in chat} | {waiting}]
starter = left and st.container(key="starters-small" if chat or waiting else "starters").pills(
    "Try asking", left, key=f"starter-{len(chat)}-{bool(waiting)}", label_visibility="collapsed" if chat or waiting else "visible")
question = st.chat_input("Ask about jobs, skills or a company, or paste a job description") or starter
if question:
    st.session_state.pop("waiting", None)
    st.container(key="ask-new").chat_message("user", avatar=":material/person:").markdown(plain(asked(question)))
    with st.container(key="reply-new").chat_message("assistant", avatar=":material/fact_check:"), st.spinner("Checking the evidence"):
        looking, route = resume.get("looking"), ""
        if not looking and len(question) <= agents.PASTED:
            try:
                route = agents.route({"question": question})["route"]
            except Exception:
                pass  # ask() below reports what went wrong
        if route == "match":  # ask for the two choices first
            st.session_state["waiting"] = question
        else:
            chat.append(ask(question, resume, compare, looking, route))
    st.rerun()
