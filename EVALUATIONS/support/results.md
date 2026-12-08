# Support precision: does the quoted span show the skill?

100 kept skills from `skills_llm.csv`, 50 from resumes and 50 from postings, sampled at random and marked by an LLM (a general chat model, not the model TraceHire runs on). Target from the presentation: 0.95.

| Documents | Supported (95% CI) |
|---|---|
| all | 0.86 (0.79 to 0.92) |
| resume | 0.88 (0.78 to 0.96) |
| job | 0.84 (0.74 to 0.94) |

Not supported (14):

* hematology: "Hematology Oncology Stem Cell Transplant and Regenerative Medicine"
* Calibration software: "maintaining the calibration of test equipment"
* graphic design: "Graphic Design"
* Mechanical Engineering: "Electrical, Mechanical, or Computer Engineering"
* history: "History"
* Vendor Manager: "Vendor Manager"
* MSEE: "MSEE"
* Troubleshooting software: "troubleshooting"
* operations: "operate tools"
* Reporting software: "reporting"
* Industry: "Industry"
* Budgeting software: "budgeting"
* Wide area network WAN software: "WAN"
* Auditing software: "Auditing"
