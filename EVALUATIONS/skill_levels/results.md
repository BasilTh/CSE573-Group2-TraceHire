# Skill levels (Rasch, provisional corpus proxy), file skills_llm.csv

- 238 resumes, 439 skills mentioned in at least 5 resumes get a level; all other skills are unplaced.
- On average 28% of a posting's skills have a level.
- Standard error of b from 50 bootstrap samples of resumes: median 0.37 logits.
- Spearman correlation with the plain frequency baseline: 0.99. The Rasch level also allows for how much each resume lists, so the two can disagree for skills that only long resumes name.

- Easy (149 skills), for example: project management (89), Microsoft Outlook (32), Microsoft Visio (23), VMware (19), Microsoft Word (17), Citrix (15), MySQL (13), soldering (12)
- Medium (161 skills), for example: ANSYS (10), telecommunications (10), Project (9), Kaizen (8), network systems (8), Oracle PeopleSoft (7), operations (7), Office 365 (6)
- Hard (129 skills), for example: Apache (6), computer hardware (6), BI (5), Google Video (5), Meetings (5), STL (5), equipment maintenance (5), personnel (5)
