# Role types: k-means clusters versus the LLM

20 E2 resumes, scored on their judged postings (labels from the E2 LLM judge). k-means: 40 clusters of the 2,000 stored posting titles; both methods read the same 30 closest postings.

| Method | Precision (95% CI) | Recall (95% CI) | Role types per resume |
|---|---|---|---|
| k-means | 0.43 (0.33 to 0.53) | 0.81 (0.67 to 0.93) | 3.0 |
| llm | 0.48 (0.32 to 0.64) | 0.29 (0.18 to 0.40) | 3.0 |

Precision: of the judged postings whose title names one of the role types, the share judged a fit. Recall: of the postings judged a fit, the share whose title names one of the role types.

Examples (first 5 resumes):

* 39835894: k-means engineer; information technology help desk; system administrator; LLM software engineer; system administrator; project manager
* 28005884: k-means engineer; rn; designer; LLM design engineer; civil engineer; project manager
* 55953734: k-means electrical engineer; engineer; engineering manager; LLM data engineer; software engineer; system engineer
* 30097175: k-means rn; application specialist; electrical engineer; LLM software engineer; data analyst; technical specialist
* 86209934: k-means engineer; rn; manufacturing engineer; LLM manufacturing engineer; process engineer; project engineer
