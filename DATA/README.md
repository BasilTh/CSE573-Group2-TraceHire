# Data

The raw downloads are too big for GitHub, so this folder holds only the small slice we use for the demo. The steps at the bottom rebuild the slice from the raw files.

## Sources

* LinkedIn Job Postings by Arsh Koneru on Kaggle, version 13. About 124,000 postings, 556 MB unpacked, license CC BY-SA 4.0. https://www.kaggle.com/datasets/arshkon/linkedin-job-postings
* Resume Dataset by S. Bhawal on Kaggle. 2,484 resumes in 24 job categories, license CC0. https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset
* O\*NET 31.0 Database from the U.S. Department of Labor. We use the Software Skills file (31,821 rows), license CC BY 4.0. https://www.onetcenter.org/database.html
* Lightcast Open Skills. We asked for access on Nov 16 and did not get it, so the O\*NET software names are our skill list.

## What is in the slice folder

* `postings.csv` has 2,000 job postings. They were picked at random from the 26,888 postings tagged Information Technology or Engineering that were left after cleaning.
* `companies.csv` has the 1,422 companies behind those postings.
* `resumes.csv` has the 238 resumes in the Information Technology (120) and Engineering (118) categories.
* `skills_vocab.csv` has 8,753 software names from O\*NET, each with its hot technology and in demand flags.
* `skills.csv` has the skills found in the resumes and postings by our first, simple extractor. It is described below.
* `skills_llm.csv` has the skills found by the LLM extractor, 50,305 rows. The page, the graph and the matching read this file.

## How we cleaned it

1. Keep the postings that LinkedIn tagged IT or ENG.
2. Drop postings with a description shorter than 30 words.
3. Drop repeats, meaning postings with exactly the same title, company and description.
4. Pick 2,000 at random with a fixed seed, so everyone gets the same slice.
5. Keep the resumes in the two categories and drop the ones with no text.
6. Mask email addresses and phone numbers in every file: letters and digits are replaced with `x` and `0`, so the text keeps its length and the character offsets stay right.

## The shared skills format

Every extractor writes its results with these columns, so the rest of the code does not care which extractor made them.

* `doc_id` is the resume ID or the job ID.
* `doc_type` is `resume` or `job`.
* `sent_id` is the number of the sentence inside the document, starting at 0.
* `sentence` is the full sentence the skill came from.
* `span` is the exact words in that sentence that named the skill.
* `skill` is the standard name of the skill.
* `vocab` says which skill list the name comes from. Right now it is always `onet`.
* `extractor` says which method found it. Right now it is always `lexicon`.
* `confidence` is a number from 0 to 1.

A row with no sentence is not allowed. That is the rule the whole project is built on.

The LLM extractor adds more columns after these (`canonical_id`, `span_start`, `span_end`,
`skill_class`, `negated`, `proficiency`, `requirement`, `check`, `model`).
See `CODE/extraction/README.md`.

## Gold labels and extractor output

* `gold/selection.csv` lists the 50 gold documents for E1: 25 resumes and 25 jobs from this slice,
  picked with seed 573. If the slice is regenerated, these IDs must stay in it.
* `gold/sheets/` has one labeling sheet per gold document, `gold/labels/A` and `gold/labels/B`
  hold the filled ones, and `gold/LABELING_GUIDE.md` says how to label.
* `extracted/gold/` has each extractor's output on the gold documents and the list of what the
  provenance check dropped.
* `cache/` holds cached LLM answers. It is not in git.

## Demo Dataset Statistics

The demo slice contains the following records:

| File | Number of Rows |
|---|---:|
| `postings.csv` | 2,000 |
| `companies.csv` | 1,422 |
| `resumes.csv` | 238 |
| `skills_vocab.csv` | 8,753 |
| `skills.csv` | 8,598 |

The 2,000 job postings were randomly selected with a fixed seed from 26,888 cleaned Information Technology and Engineering postings. The original LinkedIn dataset contained approximately 124,000 postings.

The resume slice contains 120 Information Technology resumes and 118 Engineering resumes.

### Salary Coverage

Of the 2,000 job postings, **594 (29.7%)** have a non-null `normalized_salary` value, while **1,406 (70.3%)** do not.

The salary coverage is based on the `normalized_salary` column in `DATA/slice/postings.csv`. A non-null value indicates that a normalized salary is recorded, not necessarily that the original job description explicitly stated a salary.

The 8,598 rows in `skills.csv` represent extracted skill mentions, not necessarily 8,598 distinct skills.

## Rebuilding the slice

1. Download the two Kaggle datasets as zip files, and the Software Skills, Occupation Data and Job Titles files from O\*NET as CSV.
2. Unzip the postings into `DATA/raw/linkedin`, put `Resume.csv` at `DATA/raw/resumes/Resume/Resume.csv`, and put the three O\*NET files in `DATA/raw/onet`.
3. Run the two scripts.

```
python CODE/make_slice.py
python CODE/pipeline.py
```

`DATA/raw` is ignored by git, so the big files stay on your own machine.

## Credit

The postings slice is a part of the LinkedIn Job Postings dataset and stays under CC BY-SA 4.0.

This folder includes information from the O\*NET 31.0 Database by the U.S. Department of Labor, Employment and Training Administration (USDOL/ETA). Used under the CC BY 4.0 license. O\*NET is a trademark of USDOL/ETA. We have modified some of this information. USDOL/ETA has not approved, endorsed, or tested these modifications.
