# E2 results: matching, skills from `skills_llm.csv`

20 resumes (10 IT, 10 Engineering, no gold documents), ranked against 2000 postings. Top 10 per method, 767 pooled pairs in this run.
Both hybrids use alpha = 0.5; a tuned alpha is in the last table. hybrid adds skill overlap to Sentence-BERT; hybrid_gcn adds the LightGCN score instead. The 20 E2 resumes are not in LightGCN's training graph.

### Automatic relevance, strict: same O*NET broad occupation (preliminary)

| Method | P@5 (95% CI) | nDCG@10 (95% CI) |
|---|---|---|
| tfidf | 0.09 (0.00 to 0.20) | 0.08 (0.01 to 0.16) |
| sbert | 0.06 (0.01 to 0.13) | 0.07 (0.02 to 0.13) |
| skills | 0.10 (0.02 to 0.21) | 0.09 (0.03 to 0.18) |
| hybrid | 0.11 (0.04 to 0.20) | 0.10 (0.04 to 0.17) |
| lightgcn | 0.10 (0.02 to 0.22) | 0.11 (0.03 to 0.23) |
| hybrid_gcn | 0.12 (0.05 to 0.21) | 0.11 (0.04 to 0.20) |

### Automatic relevance, lenient: same O*NET minor group (preliminary)

| Method | P@5 (95% CI) | nDCG@10 (95% CI) |
|---|---|---|
| tfidf | 0.20 (0.08 to 0.34) | 0.17 (0.07 to 0.27) |
| sbert | 0.16 (0.07 to 0.27) | 0.18 (0.09 to 0.29) |
| skills | 0.19 (0.07 to 0.33) | 0.19 (0.09 to 0.32) |
| hybrid | 0.20 (0.09 to 0.33) | 0.20 (0.09 to 0.32) |
| lightgcn | 0.20 (0.08 to 0.35) | 0.19 (0.08 to 0.34) |
| hybrid_gcn | 0.23 (0.11 to 0.38) | 0.23 (0.12 to 0.37) |

How each resume title was mapped is in `onet_labels.csv`. Titles such as "Objective" or "ENGINEERING TECH" map poorly, so treat these numbers as a rough first look.

### Judged relevance (labels from an LLM judge; an unjudged pair counts as not a fit)

| Method | P@5 (95% CI) | nDCG@10 (95% CI) | Top-10 pairs judged |
|---|---|---|---|
| tfidf | 0.65 (0.53 to 0.76) | 0.64 (0.52 to 0.74) | 200 of 200 |
| sbert | 0.56 (0.41 to 0.70) | 0.56 (0.42 to 0.69) | 200 of 200 |
| skills | 0.43 (0.28 to 0.57) | 0.44 (0.31 to 0.57) | 200 of 200 |
| hybrid | 0.49 (0.36 to 0.62) | 0.51 (0.38 to 0.64) | 200 of 200 |
| lightgcn | 0.31 (0.19 to 0.45) | 0.32 (0.19 to 0.46) | 200 of 200 |
| hybrid_gcn | 0.58 (0.44 to 0.72) | 0.57 (0.45 to 0.70) | 200 of 200 |

The fit labels were written by an LLM judge. The judge is a general chat model, not the model TraceHire runs on. It saw what `judge_copy.py` shows: the resume's title, skills and first lines, and the posting's title, company, place and first lines. A person marked 50 of the pairs without seeing the LLM judge's labels: they agree on 45 (90%), Cohen's kappa 0.79.

767 of this run's 767 pooled pairs are judged.

### Tuning alpha, leaving one resume out (condensed lists: only judged pairs are ranked)

alpha 1 is Sentence-BERT alone and alpha 0 the other score alone. These numbers rank judged pairs only. While some top-10 pairs are unjudged they run higher than the table above; once all are judged the alpha 0.5 rows match it.

| Method | P@5 (95% CI) | nDCG@10 (95% CI) |
|---|---|---|
| sbert + skills, alpha 0.5 | 0.49 (0.36 to 0.62) | 0.51 (0.38 to 0.64) |
| sbert + skills, alpha tuned | 0.57 (0.42 to 0.72) | 0.59 (0.44 to 0.72) |
| sbert + lightgcn, alpha 0.5 | 0.58 (0.44 to 0.72) | 0.57 (0.45 to 0.70) |
| sbert + lightgcn, alpha tuned | 0.50 (0.35 to 0.66) | 0.50 (0.36 to 0.64) |

skills: alpha chosen 0.9 to 0.9, median 0.9; lightgcn: alpha chosen 0.5 to 0.9, median 0.9.
