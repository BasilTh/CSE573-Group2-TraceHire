"""Job matching widget: for the jobs in one answer, why each one fits you more or less.

The chat opens it under a job answer (app.rank_dialog). Rows are the jobs, ranked by how
many of their skills your resume names (full matches), then by partial matches. Columns
are the skills those jobs ask for, from Easy to Hard by the Rasch levels in
CODE/skill_levels.py, then the skills too few of our resumes name to give a level.
Only the MAX_SKILLS skills the jobs ask for most are shown, so the plot stays readable.
A dot is
  full     your resume names the skill itself,
  partial  your resume names a related skill (one name contains the other, or postings
           often ask for the two together), shown with the skill it rests on,
  missing  neither.
An empty circle means the job does not ask for that skill. Partial matches only break ties: they
are hints, not proof, so they never count as having the skill. Clicking a dot shows the
resume sentences behind it.
"""
import re
from collections import Counter, defaultdict
from functools import cache
from itertools import zip_longest

import pipeline
import skill_levels

MAX_SKILLS = 18     # columns shown
TOGETHER = 0.2      # Jaccard overlap of the postings two skills appear in, to call them related
MIN_POSTINGS = 5
GENERIC = {"software", "data", "management", "network", "security", "development", "design", "engineering",
           "analysis", "systems", "system", "testing", "services", "microsoft", "tools", "skills", "technology"}


@cache
def postings_of():
    out = defaultdict(set)
    for job_id, wanted in pipeline.job_skills().items():
        for s in wanted:
            out[s].add(job_id)
    return out


def words(name):
    return set(re.findall(r"[a-z0-9+#.]+", name.lower())) - GENERIC


@cache
def related(a, b):
    """How strongly skill b stands in for skill a (0 = not related)."""
    if a == b:
        return 0.0
    wa, wb = words(a), words(b)
    if wa and wb and (wa <= wb or wb <= wa):
        return 1.0
    pa, pb = postings_of().get(a, set()), postings_of().get(b, set())
    if len(pa) < MIN_POSTINGS or len(pb) < MIN_POSTINGS:
        return 0.0
    j = len(pa & pb) / len(pa | pb)
    return j if j >= TOGETHER else 0.0


def columns(jobs):
    """The skills shown, in display order, each with its level: the ones with a level from Easy to
    Hard, then the rest. At most MAX_SKILLS: the ones most of the jobs ask for, then each job's
    own in turn, so every row keeps some of its skills."""
    levels, asked = skill_levels.table(), Counter(s for _, wanted in jobs for s in set(wanted))
    per_job = [sorted(set(wanted), key=lambda s: (-asked[s], s)) for _, wanted in jobs]
    shown = sorted(dict.fromkeys(s for turn in zip_longest(*per_job) for s in turn if s), key=lambda s: -asked[s])[:MAX_SKILLS]
    placed = sorted((s for s in shown if s in levels), key=lambda s: levels[s]["b"])
    return ([{"skill": s, "tier": levels[s]["tier"], "b": levels[s]["b"]} for s in placed] +
            [{"skill": s, "tier": "", "b": None} for s in shown if s not in levels])


def grid(jobs, you):
    """jobs: (name, skills) pairs. you: your skills, each with the resume sentences that name it.
    Returns the columns and the jobs ranked best fit first, each with one cell for every skill
    it asks for: status, the skill it rests on, the sentences."""
    cols, ranked = columns(jobs), []
    for name, wanted in jobs:
        cells = []
        for s in set(wanted):
            if s in you:
                cells.append({"skill": s, "status": "Full", "via": s, "evidence": you[s]})
                continue
            score, via = max(((related(s, t), t) for t in you), default=(0.0, None))
            cells.append({"skill": s, "status": "Partial", "via": via, "evidence": you[via]} if score else
                         {"skill": s, "status": "Missing", "via": None, "evidence": []})
        ranked.append({"job": name, "asks": len(cells), "full": sum(c["status"] == "Full" for c in cells),
                       "partial": sum(c["status"] == "Partial" for c in cells), "cells": cells})
    ranked.sort(key=lambda r: (-r["full"], -r["partial"], r["job"]))
    return cols, ranked



SAYS = {"Full": "You have it", "Partial": "You have something related", "Missing": "Not in your resume",
        "None": "The job does not ask for it"}
FILL = {"Full": "#204242", "Partial": "#F9C982", "Missing": "#A9BBBC", "None": "transparent"}
EDGE = {**FILL, "None": "#B4C2C1"}  # an empty circle


def chart(jobs, you, key="rank"):
    """Draws the dot plot and, under it, the resume sentences behind the dot the person clicks."""
    import altair as alt
    import pandas as pd
    import streamlit as st

    cols, ranked = grid(jobs, you)
    if not cols:
        st.info("We found no skills to compare for these jobs.")
        return
    label = {c["skill"]: pipeline.shown_name(c["skill"]) for c in cols}
    short = {s: (n if len(n) <= 22 else n[:21].rstrip() + "…") for s, n in label.items()}
    label = short if len(set(short.values())) == len(short) else label  # two long names may share a start
    label = {c["skill"]: label[c["skill"]] + (f' · {c["tier"]}' if c["tier"] else "") for c in cols}
    row = {r["job"]: r["job"] if len(r["job"]) <= 52 else r["job"][:51].rstrip() + "…" for r in ranked}
    data = []
    for r in ranked:
        cells = {c["skill"]: c for c in r["cells"]}
        for c in cols:
            cell = cells.get(c["skill"], {"status": "None", "via": None})
            data.append({"row": row[r["job"]], "job": r["job"], "skill": c["skill"], "column": label[c["skill"]],
                         "status": SAYS[cell["status"]],
                         "names": pipeline.shown_name(cell["via"]) if cell["status"] == "Partial" else ""})
    pick = alt.selection_point(name="pick", fields=["job", "skill"])
    legend = alt.Legend(orient="bottom", title=None, labelFontSize=13, labelLimit=300, symbolSize=150, symbolStrokeWidth=1.5)
    dots = alt.Chart(pd.DataFrame(data)).mark_point(filled=True, opacity=1, strokeWidth=1.5).encode(
        x=alt.X("column:N", sort=list(label.values()), title=None, scale=alt.Scale(domain=list(label.values())),
                axis=alt.Axis(labelAngle=-40, labelLimit=260, labelOverlap=False, orient="top", labelFontSize=13,
                              domain=False, ticks=False, labelPadding=10)),
        y=alt.Y("row:N", sort=list(row.values()), title=None, scale=alt.Scale(domain=list(row.values())),
                axis=alt.Axis(labelLimit=460, labelOverlap=False, labelFontSize=13, domain=False, ticks=False, labelPadding=14)),
        fill=alt.Fill("status:N", scale=alt.Scale(domain=list(SAYS.values()), range=list(FILL.values())), legend=legend),
        stroke=alt.Stroke("status:N", scale=alt.Scale(domain=list(SAYS.values()), range=list(EDGE.values())), legend=legend),
        size=alt.condition(pick, alt.value(300), alt.value(190)),
        tooltip=[alt.Tooltip("job:N", title="job"), alt.Tooltip("column:N", title="skill"), "status", "names"],
    ).add_params(pick).properties(width=alt.Step(40), height=alt.Step(40), background="transparent"
                                  ).configure_view(stroke=None).configure_axis(grid=False)
    event = st.altair_chart(dots, width="content", on_select="rerun", key=key)

    picked = (event or {}).get("selection", {}).get("pick") or []
    job = picked and next((r for r in ranked if r["job"] == picked[0]["job"]), None)
    cell = job and next((c for c in job["cells"] if c["skill"] == picked[0]["skill"]), None)
    if not cell:
        st.caption(f'{job["job"]} does not ask for {pipeline.shown_name(picked[0]["skill"])}.' if job else
                   "Click a dot to see the sentence in your resume behind it.")
        return
    skill = pipeline.shown_name(cell["skill"])
    st.markdown(f'**{skill}**, asked for by {job["job"]}: {SAYS[cell["status"]].lower()}')
    if cell["status"] == "Missing":
        asking = sum(any(c["skill"] == cell["skill"] for c in r["cells"]) for r in ranked)
        st.write(f"Your resume does not name {skill} or anything related to it. "
                 f"{asking} of these {len(ranked)} jobs ask for it.")
        return
    if cell["status"] == "Partial":
        st.write(f'Your resume does not name {skill}, but it names {pipeline.shown_name(cell["via"])}, '
                 "which is related. That is a hint, not proof of the skill.")
    for s in cell["evidence"][:3]:
        st.markdown(f"> {s[:400]}{'...' if len(s) > 400 else ''}")


if __name__ == "__main__":
    # Checks on the real data: the order of columns, the ranking, and what each kind of dot rests on.
    stored = sorted(pipeline.job_skills().items(), key=lambda kv: -sum(s in skill_levels.table() for s in kv[1]))[:4]
    jobs = [(job_id, sorted(wanted)) for job_id, wanted in stored]
    you = {s: ["I use it."] for s in jobs[0][1]}
    cols, ranked = grid(jobs, you)
    b = [c["b"] for c in cols if c["b"] is not None]
    assert len(cols) <= MAX_SKILLS and b == sorted(b) and all(c["b"] is None for c in cols[len(b):]), cols
    assert all(len(r["cells"]) == r["asks"] for r in ranked)
    assert all(any(c["skill"] == col["skill"] for c in r["cells"] for col in cols) for r in ranked), "a row with no dot"
    assert ranked[0]["job"] == jobs[0][0] and ranked[0]["full"] == ranked[0]["asks"] == len(jobs[0][1])
    assert [(-r["full"], -r["partial"]) for r in ranked] == sorted((-r["full"], -r["partial"]) for r in ranked)
    assert all(c["evidence"] == ["I use it."] for r in ranked for c in r["cells"] if c["status"] != "Missing")
    assert all(not c["evidence"] for r in ranked for c in r["cells"] if c["status"] == "Missing")
    assert grid(jobs, {})[1][0]["full"] == 0
    assert related("Microsoft Azure", "Azure DevOps") and not related("Python", "Python")
    print(len(cols), "skills;", [(r["job"], r["full"], r["partial"], r["asks"]) for r in ranked])
