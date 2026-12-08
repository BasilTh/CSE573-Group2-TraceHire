# E4 results: plain LLM versus TraceHire

35 questions on 5 test resumes, model `llama4-scout-17b`.
The job and skill answers use live postings from company job boards, read on 2026-12-08.

Routing: 35 of 35 questions reached the agent of their kind.
Citations: 179 kept, 0 removed as pointing to no source; 0 answers cite nothing.
Median seconds per answer: plain LLM 6.6, TraceHire 3.3.
Median answer length: plain LLM 2068 characters, TraceHire 595. A grader may tell the two apart by length alone.
Text2SQL execution accuracy: 8 of 10 queries give the gold query's answer.

Which answer is better was graded by two LLM judges. A person graded 20 of the questions the same way, without seeing the judges' marks. Each saw the start of the resume, the question and the two answers as A and B in random order. The judges are two different general chat models, and neither is the model TraceHire runs on. LLM judge 2 was also used as a coding tool while we wrote TraceHire, so it is not a fully independent judge.

LLM judge 1: 35 of 35 judged. TraceHire preferred (tie = half) 0.71 (0.57 to 0.86) (95% CI).
  advice: 0.60
  company: 0.80
  data: 1.00
  fit: 0.20
  match: 0.60
  resume: 0.80
LLM judge 2: 35 of 35 judged. TraceHire preferred (tie = half) 0.71 (0.57 to 0.86) (95% CI).
  advice: 0.60
  company: 0.80
  data: 1.00
  fit: 0.20
  match: 0.60
  resume: 0.80
The human grader: 20 of 35 judged. TraceHire preferred (tie = half) 0.85 (0.70 to 1.00) (95% CI).
  advice: 0.50
  company: 0.75
  data: 1.00
  fit: 0.50
  match: 1.00
  resume: 1.00

LLM judge 1 and LLM judge 2 gave the same mark on 35 of 35 questions.
LLM judge 1 and the human grader gave the same mark on 20 of 20 questions.
LLM judge 2 and the human grader gave the same mark on 20 of 20 questions.
