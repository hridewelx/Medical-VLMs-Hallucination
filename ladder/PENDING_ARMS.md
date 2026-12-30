# Proposal items that were not run

Costs are GPU-hours on the 16 GB card, at the rates measured in this repository.

| item | reason | cost |
|---|---|---|
| R5, X-ray only, 2,000 items | the deduplicated pool has only 789 X-ray items; run as RADC500 at 500 items | about 3 h for a 789-item version |
| LP-FT | LoRA on a tied-embedding model has no new head to probe; the anchored arm is the tested analogue | about 3 h |
| MedGemma and Gemma replication | mean confidence is 0.987 to 0.988, so there is no room for inflation | not measured |
| LLaVA-Med-7B replication | needs a 4-bit training path for that model | not measured |
| Three-cause judge protocol and judge audit | replaced by constrained scoring; the knowledge and context subsets need MIMIC data | API cost, no GPU |
| Consistency on the full battery | the instrument was fixed on a 1,001-item subset | 40 to 54 h for 46 runs |
| Abstention arm | risk at fixed coverage is the nearest existing endpoint | about 0.25 h per run |
| Decoding sensitivity | the constrained instrument has no decoding freedom | about 0.25 h per run |

OmniMedVQA was listed here and was run later as the unexposed set (`PREREG_NOTE_E1_OM7.md`).
