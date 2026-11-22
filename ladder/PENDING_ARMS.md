# Items of the proposal that are not reported, and why

Costs use rates measured in this repository on the 16 GB card: training 0.80 to 0.88 s per example-pass (an epoch
over n items is n passes); greedy evaluation of the 3,471-item battery 808 to 1,013 s; the consistency pass 889 to
1,206 s per 1,001 items; MedVH greedy evaluation about 3.3 to 4 items per second. Where nothing was measured, the
cost says so.

| Item | What it would test | Why it is not reported | Cost (GPU-hours) |
|---|---|---|---|
| R5, X-ray only, 2,000 items | Modality narrowness at the R3 scale | Infeasible as specified: the deduplicated pool holds 789 X-ray items (794 with the five VQA-RAD items) against a 2,000-item design. Realised as RADC500, a single X-ray cell at N = 500. | A 789-item variant would be about 1 h per seed, 3 h for three seeds, and could not be step-matched to R3 |
| LP-FT | Whether feature distortion from a new head explains the damage | The premise does not transfer: a tied-embedding generative VLM has no new head and LoRA starts at the identity. The tested analogue is the base-anchored arm. | A late-layers-first analogue: about 3 h for three seeds at 500 items, plus a new pre-registration |
| MedGemma and Gemma replication | Whether the rise appears in another model family | Both stock models sit at mean constrained confidence 0.987 to 0.988, so confidence inflation cannot be measured there (ceiling). The training path in the pilot is Qwen-specific. | Not measured: no Gemma training run exists; new train and evaluation code is needed first |
| LLaVA-Med-7B replication | Same | Needs a 4-bit QLoRA path that does not exist in this repository | Not measured |
| MedHEval three-cause judge protocol and 300-item judge audit | Per-cause rates on open-ended answers with an LLM judge | Replaced by closed-ended constrained scoring, which removes the judge from the causal path. MedHEval's knowledge and context subsets need credentialed MIMIC data that the project does not hold. | No GPU; API cost of USD 150 to 250 (the proposal's figure, unconfirmed) plus a human audit of 300 items |
| Consistency over the full battery | Instrument agreement on every item | The instrument was frozen on a 1,001-item subset by design | About 52 to 70 min per run (3.47 times the measured pass); all 46 runs about 40 to 54 h |
| OOD transfer on OmniMedVQA | Transfer to a broader public benchmark | No loader exists; MedVH already supplies out-of-benchmark transfer | Evaluation only: a 4,000-item subset is about 17 to 20 min per adapter, so 24 adapters plus the base about 7 to 8 h |
| Abstention arm | Whether withholding low-confidence answers adds anything beyond temperature scaling | Needs a new prompt and evaluation path; risk at fixed coverage is the nearest existing endpoint | A greedy pass is about 14 to 17 min per run |
| Decoding-sensitivity control | Whether the conclusions hold under other decoding | The constrained-letter instrument has no decoding freedom; the consistency and verbalised passes are the partial coverage | As the abstention arm |
