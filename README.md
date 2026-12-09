# TraceHire

A LinkedIn Assistant built for CSE 573 Semantic Web Mining at Arizona State University, Fall 2026. We are Group 2, Project 3.

TraceHire is a career coach you can chat with. You give it your resume and it finds jobs that fit you, tells you which skills are worth learning next, looks up companies, and checks how well you fit a job description you paste in.

We built it around one rule. Every skill the assistant lists has to point back to the exact sentence it came from. If it cannot show that sentence, the skill is dropped.

## Why

Most career tools hand everyone the same tips. AI tools have a second problem, which is that they often list skills that are nowhere in your resume. We wanted advice you can check for yourself.

## How it works

1. We split resumes and job postings into sentences.
2. An LLM (`llama4-scout-17b` on the ASU Research Computing API) reads each sentence and pulls out the skills it mentions, each with the words it quotes. A skill whose quote is not in the sentence is thrown out. For a resume or posting that is new to us (your upload, a pasted job description, a live posting), the LLM only lists the skills and our code finds each one in a sentence. A skill written nowhere is thrown out. In experiment E1 this finds more of the skills at the same precision.
3. Skill names are matched to the O\*NET software list where they can be, so "AWS" and "Amazon Web Services" count as one skill.
4. The results go into a Neo4j knowledge graph (candidates, jobs, skills, companies, locations), and every skill edge keeps its source sentence. The agents ask the graph which stored postings are closest to a resume and what a company hires for.
5. When you ask something, a LangGraph orchestrator hands the question to one agent: job matching, skill advice, resume tips, company research (with web search), companies that hire people like you, fit with a pasted job description, or questions about our job data (Text2SQL over SQLite). Each agent may only use numbered sources, and a check removes any citation to a source that does not exist.
6. The jobs you are shown are live ones. The stored postings tell which kinds of roles your resume fits, and then TraceHire reads today's postings for those roles from company job boards, with the same LLM, and keeps a skill only when it is written in a sentence of the posting. A long posting names 40 to 60 skills, many of them general words, so one more request picks the skills the job mainly needs (at most 12), and the match is counted over those. When no live posting fits, TraceHire says so and names the roles and skills to search for elsewhere. That is where the job list, the skills to learn and the companies like you come from, and each posting has a link to apply. Before the first job answer the chat asks, as options to pick, whether you want an internship or a full time job, and for a full time job your years of work experience. It then lists only such postings. An internship is a posting with "intern" or "co-op" in its title, and the years a posting asks for are read from its text ("5+ years of experience") or guessed from a level word in its title.
7. Under a job answer, "Compare these jobs skill by skill" opens a dot plot: the jobs as rows, best fit first, the 18 skills they ask for most as columns, from easy to hard, and a dot where your resume shows the skill in full, in part or not at all. An empty circle means the job does not ask for that skill. Clicking a dot shows the resume sentence behind it. The easy to hard order comes from a Rasch model fitted on our dataset's resumes, and a skill too few of them name has no level.

For job matching we compare TF-IDF, Sentence-BERT, skill overlap, LightGCN and two hybrids (experiment E2).

## Data

* LinkedIn Job Postings from Kaggle (A. Koneru). We use 2,000 IT and engineering postings from it.
* Resume Dataset from Kaggle (S. Bhawal). We use its 238 IT and engineering resumes.
* O\*NET 31.0 from the US Department of Labor, for skill names and the hot technology flags.

All three are public. We do not scrape LinkedIn, and the assistant never contacts real people. Email addresses and phone numbers in the data files are masked. `DATA/README.md` has the sources, licences and cleaning steps.

The chat also reads live postings from the public job board APIs of Greenhouse, Lever and Ashby, which need no key or login. We read the boards of 53 companies, listed in `CODE/live_jobs.py`, keep the US postings and cache them for the day in `DATA/cache/live`. They cover only those companies, not the whole job market. Live postings change every day, so experiments E1 to E3 use only the stored 2024 postings. E4 tests the chat as you would use it, so its job and skill answers use the live postings of the day it ran, which its results file names.

## Folders

* `CODE` has the source code. The LLM skill extraction and E1 are in `CODE/extraction` (see its README).
* `DATA` has the data slice and how we made it. Gold labels for E1 are in `DATA/gold`.
* `EVALUATIONS` has experiments E1 to E4 and their results.

## How to run

You need Python 3.10 or newer and a key for the ASU Research Computing API, which works like the OpenAI API (https://docs.rc.asu.edu/ai/api).

```
pip install -r requirements.txt
cp .env.example .env
streamlit run CODE/app.py --server.address localhost
```

Put your key in `.env` before you start the page.

**The ASU API only answers from inside the ASU network.** Off campus, connect to the ASU VPN first (Cisco Secure Client, `sslvpn.asu.edu`). Without it every question fails after about 10 seconds with a message that the service is not reachable.

Then:

* Upload a resume as PDF or text, or paste it. The LLM reads it in about 30 seconds.
* The first question about jobs can take up to a minute and a half, because the LLM has to read each live posting (about 8 seconds each on the ASU API). The page starts reading as soon as your resume is in, and a posting it has read once is cached, so later answers are quicker.
* Or pick "Try a sample resume" on the opening page to load one of the dataset's resumes, which are already read.
* Turn on "Compare with a plain LLM" to see the same question answered with no evidence, next to TraceHire's answer.
* To load the knowledge graph into your own Neo4j, put the `NEO4J_` settings in `.env` and run `python CODE/graph.py skills_llm.csv`. The chat asks Neo4j first. When Neo4j does not answer, it reads the same facts from `DATA/slice`, so the chat also runs without a database. `python CODE/graph.py check` shows that the graph and the files give the same answers.

The page has no login, so keep it on localhost. Uploaded resumes are sent to the LLM API, and the model's answers about their sentences are cached in `DATA/cache` on your machine.

## What we wrote and what we used

We wrote the code in `CODE`: the data slice, the extraction prompts and checks, the graph loader, matching and skill advice, the Rasch skill levels, LightGCN (written from the paper in PyTorch), the agents and their citation check, Text2SQL, the page, and the four experiments. AI tools (Claude) were used for code and drafting.

We use these libraries and models and did not change them:

* Streamlit 1.68 (Apache 2.0) and Altair 6.4 (BSD 3-Clause) for the page and the dot plot
* LangGraph 1.2 (MIT) and langchain-openai 1.8 (MIT) for the orchestrator and LLM calls
* pandas 3.1, NumPy 2.5, SciPy 1.18, scikit-learn 1.9 and NetworkX 3.7 (all BSD) for data, TF-IDF and statistics
* PyTorch 2.15 (BSD style) for LightGCN
* sentence-transformers 6.3 (Apache 2.0) with the all-MiniLM-L6-v2 model (Apache 2.0)
* neo4j 6.4 Python driver (Apache 2.0) and Neo4j Aura Free for the graph
* pypdf 7.3 (BSD 3-Clause), requests 2.34 (Apache 2.0), python-dotenv 1.2 (BSD 3-Clause), tqdm 4.70 (MPL 2.0 and MIT), certifi (MPL 2.0)
* Llama 4 Scout 17B (Llama 4 Community License), served by ASU Research Computing

## Team

* Bharat Johnson: data and ontology
* Mathew Abraham Palliambil: extraction
* Rishikumar Senthilvel: graph and recommendation
* Basil Shibu Thomas: agents and interface
