"""The Neo4j knowledge graph: loads the data slice into it and answers the chat's questions
about stored facts (login in .env).

Nodes: Candidate (resume), Job, Skill, Company, Location.
Edges: (Candidate)-[:HAS_SKILL]->(Skill), (Job)-[:REQUIRES_SKILL]->(Skill),
       (Job)-[:POSTED_BY]->(Company), (Job)-[:LOCATED_IN]->(Location).
Every skill edge is one mention and carries its provenance: doc_id, sent_id,
sentence, span, extractor, confidence. A row with no sentence or span is not loaded,
and certifications (skill_class = cert) are not loaded as skills.

Run from the repo root. Loading wipes the database and loads it again:

    python CODE/graph.py                    # skills from the LLM extractor (DATA/slice/skills_llm.csv)
    python CODE/graph.py skills.csv         # skills from the word list
    python CODE/graph.py check              # changes nothing: the graph answers must equal the file answers

The agents ask the graph two things (closest_jobs and company_hiring below). When Neo4j does
not answer they read the same facts from the files the graph was loaded from (agents.stored).
Experiments E1 to E3 read only the files, so they can be rerun without a database. E4 runs
the agents as the chat does.
"""
import csv
import os
import sys
from functools import cache

import certifi
from dotenv import load_dotenv
from neo4j import GraphDatabase, TrustCustomCAs

import pipeline

load_dotenv(pipeline.SLICE.parent.parent / ".env")
BATCH = 1000


def driver():
    # Aura's certificate chain is fine, but some Python builds do not trust its
    # root, so check it against certifi's roots instead of the system store.
    uri = os.environ["NEO4J_URI"].replace("neo4j+s://", "neo4j://")
    # Short timeouts: a sleeping free instance must fail fast, so the chat can use the files instead.
    return GraphDatabase.driver(uri, auth=(os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"]),
                                encrypted=True, trusted_certificates=TrustCustomCAs(certifi.where()),
                                connection_timeout=5, max_transaction_retry_time=5)


@cache
def _shared():
    return driver()  # one connection for every query: a new one costs about 1.5 seconds each time


def query(cypher, **params):
    return _shared().execute_query(cypher, params, database_=os.getenv("NEO4J_DATABASE", "neo4j")).records


def closest_jobs(skills, k=30):
    """The k stored postings whose required skills overlap most with these skill names (Jaccard:
    shared / all skills of either). The same ranking as pipeline.match_jobs, as one graph query."""
    return [dict(r) for r in query(
        "MATCH (j:Job)-[:REQUIRES_SKILL]->(s:Skill) WHERE s.name IN $skills "
        "WITH j, collect(DISTINCT s.name) AS shared "
        "MATCH (j)-[:REQUIRES_SKILL]->(t:Skill) "
        "WITH j, shared, count(DISTINCT t.name) AS wanted "
        "RETURN j.id AS job_id, j.title AS title, shared, "
        "       toFloat(size(shared)) / ($n + wanted - size(shared)) AS score "
        "ORDER BY score DESC, job_id DESC LIMIT $k", skills=sorted(skills), n=len(set(skills)), k=k)]


def company_hiring(company_id, k=10):
    """How many stored postings a company has, and the k skills they ask for most."""
    postings = query("MATCH (:Company {id: $id})<-[:POSTED_BY]-(j:Job) RETURN count(j) AS n", id=company_id)[0]["n"]
    skills = query("MATCH (:Company {id: $id})<-[:POSTED_BY]-(j:Job)-[:REQUIRES_SKILL]->(s:Skill) "
                   "RETURN s.name AS skill, count(DISTINCT j) AS n ORDER BY n DESC, skill LIMIT $k", id=company_id, k=k)
    return {"postings": postings, "hiring_for": [r["skill"] for r in skills]}


def check():
    """The graph must give the file answers: the closest postings for the 20 E2 resumes, and
    what the 5 companies with the most postings hire for."""
    from collections import Counter
    pipeline.SKILLS_FILE = "skills_llm.csv"
    have = {}
    for r in pipeline.skill_rows():
        if r["doc_type"] == "resume":
            have.setdefault(r["doc_id"], set()).add(r["skill"])
    e2 = pipeline.SLICE.parent.parent / "EVALUATIONS" / "e2" / "resumes.csv"
    for rid in [r["resume_id"] for r in csv.DictReader(open(e2))]:
        files = [(j["job_id"], j["score"]) for j in pipeline.match_jobs(have[rid], k=30)]
        ours = [(j["job_id"], round(j["score"], 3)) for j in closest_jobs(have[rid], k=30)]
        assert ours == files, (rid, [x for x in zip(ours, files) if x[0] != x[1]][:3])
    top = Counter(j["company_id"] for j in pipeline.read("postings.csv") if j["company_id"]).most_common(5)
    wanted = pipeline.job_skills()
    for company_id, n in top:
        got = company_hiring(company_id)
        posted = [j["job_id"] for j in pipeline.read("postings.csv") if j["company_id"] == company_id]
        counts = Counter(s for j in posted for s in wanted.get(j, ()))
        assert got["postings"] == n == len(posted), (company_id, got["postings"], n)
        # Skills with the same count can come in another order, so compare the counts.
        assert [counts[s] for s in got["hiring_for"]] == [c for _, c in counts.most_common(10)], (company_id, got)
    print(f"check passed: the graph and the files agree on 20 resumes and {len(top)} companies")


def skill_id(row):
    return pipeline.skill_key(row["canonical_id"]) if row.get("canonical_id") else f'{row["vocab"]}:{row["skill"].lower()}'


def load(skills_file="skills_llm.csv"):
    jobs, companies = pipeline.read("postings.csv"), pipeline.read("companies.csv")
    skills = [{**r, "skill_id": skill_id(r), "sent_id": int(r["sent_id"]), "confidence": float(r["confidence"] or 0)}
              for r in pipeline.skill_rows(skills_file) if r["sentence"] and r["span"]]

    with driver() as d, d.session(database=os.getenv("NEO4J_DATABASE", "neo4j")) as s:
        s.run("MATCH (n) CALL (n) { DETACH DELETE n } IN TRANSACTIONS OF 5000 ROWS").consume()
        for label, key in (("Candidate", "id"), ("Job", "id"), ("Skill", "id"), ("Company", "id"), ("Location", "name")):
            s.run(f"CREATE CONSTRAINT IF NOT EXISTS FOR (n:{label}) REQUIRE n.{key} IS UNIQUE").consume()

        def batches(cypher, rows):
            for i in range(0, len(rows), BATCH):
                s.run(cypher, rows=rows[i:i + BATCH]).consume()

        batches("UNWIND $rows AS r MERGE (c:Company {id: r.company_id}) "
                "SET c.name = r.name, c.size = r.company_size, c.city = r.city, c.state = r.state", companies)
        batches("UNWIND $rows AS r MERGE (j:Job {id: r.job_id}) "
                "SET j.title = r.title, j.salary = r.normalized_salary, j.views = r.views "
                "MERGE (l:Location {name: r.location}) MERGE (j)-[:LOCATED_IN]->(l) "
                "WITH j, r WHERE r.company_id <> '' "
                "MATCH (c:Company {id: r.company_id}) MERGE (j)-[:POSTED_BY]->(c)", jobs)
        batches("UNWIND $rows AS r MERGE (c:Candidate {id: r.resume_id}) SET c.category = r.category",
                pipeline.read("resumes.csv"))
        for doc_type, node, rel in (("resume", "Candidate", "HAS_SKILL"), ("job", "Job", "REQUIRES_SKILL")):
            batches("UNWIND $rows AS r MERGE (s:Skill {id: r.skill_id}) SET s.name = r.skill, s.source = r.vocab "
                    f"WITH s, r MATCH (d:{node} {{id: r.doc_id}}) "
                    f"CREATE (d)-[:{rel} {{doc_id: r.doc_id, sent_id: r.sent_id, sentence: r.sentence, "
                    "span: r.span, extractor: r.extractor, confidence: r.confidence}]->(s)",
                    [r for r in skills if r["doc_type"] == doc_type])
    return len(skills)


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        sys.exit(check())
    n = load(*sys.argv[1:])
    counts = {r["label"]: r["n"] for r in query("MATCH (n) RETURN labels(n)[0] AS label, count(*) AS n")}
    edges = {r["type"]: r["n"] for r in query("MATCH ()-[e]->() RETURN type(e) AS type, count(*) AS n")}
    assert edges.get("HAS_SKILL", 0) + edges.get("REQUIRES_SKILL", 0) == n, (n, edges)
    assert not query("MATCH ()-[e:HAS_SKILL|REQUIRES_SKILL]->() WHERE e.span IS NULL OR e.sentence IS NULL RETURN e LIMIT 1")
    assert not query("MATCH (s:Skill) WHERE NOT (s)<--() RETURN s LIMIT 1")  # no orphan Skill
    print("loaded:", counts, edges)
