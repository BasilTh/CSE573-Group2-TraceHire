# E4 results: plain LLM versus TraceHire

40 questions on 5 test resumes, model `llama4-scout-17b`.
The job and skill answers use live postings from company job boards, read on 2026-12-07.

Routing: 40 of 40 questions reached the agent of their kind.
Citations: 172 kept, 0 removed as pointing to no source; 0 answers cite nothing.
Median seconds per answer: plain LLM 9.9, TraceHire 4.6.
Median answer length: plain LLM 2106 characters, TraceHire 600. A grader may tell the two apart by length alone.
Text2SQL execution accuracy: 8 of 10 queries give the gold query's answer.

Which answer is better was graded by two LLM judges. A person graded 20 of the questions the same way, without seeing the judges' marks. Each saw the start of the resume, the question and the two answers as A and B in random order. The judges are two different general chat models, and neither is the model TraceHire runs on. LLM judge 2 was also used as a coding tool while we wrote TraceHire, so it is not a fully independent judge.

LLM judge 1: 40 of 40 judged. TraceHire preferred (tie = half) 0.57 (0.42 to 0.72) (95% CI).
  advice: 0.40
  company: 0.20
  data: 1.00
  fit: 0.40
  match: 0.80
  outreach: 0.80
  resume: 0.00
LLM judge 2: 40 of 40 judged. TraceHire preferred (tie = half) 0.78 (0.65 to 0.90) (95% CI).
  advice: 1.00
  company: 1.00
  data: 1.00
  fit: 0.20
  match: 0.60
  outreach: 0.60
  resume: 0.80
The human grader: 20 of 40 judged. TraceHire preferred (tie = half) 0.70 (0.50 to 0.90) (95% CI).
  advice: 0.50
  company: 1.00
  data: 1.00
  fit: 0.50
  match: 0.00
  outreach: 0.67
  resume: 0.67

LLM judge 1 and LLM judge 2 gave the same mark on 24 of 40 questions.
LLM judge 1 and the human grader gave the same mark on 13 of 20 questions.
LLM judge 2 and the human grader gave the same mark on 17 of 20 questions.
