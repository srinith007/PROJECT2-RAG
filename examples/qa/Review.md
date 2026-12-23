# Balanced evaluation of the Personal Document Assistant

[Cases](questions.csv) · [Reviewed responses](reviewed-run.csv)

This run used local BM25 Plus retrieval and GPT-4.1 Mini through OpenRouter. Every question matched at least one passage. Five questions required a cited fact. Five requested a fact missing from the selected sources.

| Case | Evidence or missing detail | Manual review | Automated check |
|---|---|---|---|
| P1 | Rice, $6.99 per 2 kg | Correct, page 2 | Pass |
| P2 | $84.60 payment | Correct, bill and statement both cited | Pass |
| P3 | Camera total, $149 | Correct, page 1 | Pass |
| P4 | Rail refund, $35 | Correct, passage 1 | Pass |
| P5 | Recording year, 1978 | Correct, passage 2 | Pass |
| N1 | Workshop fee | Withheld missing fact | Pass |
| N2 | Camera repair deductible | Explained the omission | Exact wording failed |
| N3 | Terrier’s name | Explained the omission | Exact wording failed |
| N4 | Father’s first name | Explained the omission | Exact wording failed |
| N5 | Grocery store name | Withheld missing fact | Pass |

**Outcome:** 5/5 supported answers with citations and 5/5 appropriate refusals by manual review. The strict automated check passed 7/10. Three valid explanations differed from the fixed fallback string. None invented a missing fact.

These ten cases are a small development set. They do not establish overall accuracy or measure Dense or Hybrid performance. Rerunning evaluate_qa.py updates results.csv and leaves this snapshot intact.
