# TraceHire

CSE 573 Semantic Web Mining, Fall 2026. Group 2, Project 3 (LinkedIn Assistant).

TraceHire is a career chatbot. You upload a resume and ask which jobs fit you, what to learn next, how to improve the resume, or about a company. Every skill it uses comes with the sentence it was found in. If it cannot show the sentence, it drops the skill.

## How to run

You need Python 3.10 or newer and a key for the ASU Research Computing API (https://docs.rc.asu.edu/ai/api).

```
pip install -r requirements.txt
cp .env.example .env
streamlit run CODE/app.py --server.address localhost
```

1. Put your API key in `.env` before starting.
2. If you are off campus, connect to the ASU VPN first. The API does not answer without it.
3. Open http://localhost:8501.

## What to try

* Upload or paste a resume, or pick "Try a sample resume".
* Ask "Which jobs fit me best?". It asks for internship or full time, then shows live postings.
* Click "Compare these jobs skill by skill" to see the dot plot.
* Turn on "Compare with a plain LLM" to see both answers side by side.

The first job answer can take up to a minute, because the LLM reads each live posting.

Neo4j is optional. Without it the chat reads the same facts from the files in `DATA/slice`.

## Folders

* `CODE` has all the source code.
* `DATA` has the data slice, the gold labels and the ontology. See `DATA/README.md`.
* `EVALUATIONS` has the results of experiments E1 to E4. See `EVALUATIONS/README.md` for how to rerun them.

## Checks

```
python CODE/pipeline.py
python -m pytest CODE/tests -q
```

## Data and credits

We use the LinkedIn Job Postings and Resume Dataset from Kaggle and O\*NET 31.0. Emails and phone numbers in the data are masked. We wrote the code in `CODE`. The libraries we use are listed in `requirements.txt`. AI tools (Claude) were used for code and drafting.

## Team

* Bharat Johnson: data and ontology
* Mathew Abraham Palliambil: extraction
* Rishikumar Senthilvel: graph and recommendation
* Basil Shibu Thomas: agents and interface
