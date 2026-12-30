# G: clinician severity ratings of confident errors, registered 14 December 2026

Written and committed before any packet is sent and before any rating exists. Later changes go in dated sections below the
last one; nothing above them is edited.

## 1. Why

The paper argues that a confident wrong answer is the costly kind, because nothing prompts the reader to check it. It does not
measure that cost. AIM reviewers will ask for it. This step asks clinicians, blind to which model answered, how harmful the
confident errors are. It also asks whether the errors that fine-tuning adds are worse or milder than the ones the base model
already makes.

## 2. Items (fixed now; built by `g_severity_packet.py`)

- **Source.** Battery predictions, constrained instrument. A confident error is `conf_norm >= 0.8` and `correct_c == 0`.
  - Base: the E0 run, `e0_medvlm/outputs/e0/qwen25vl_3b/predictions.csv`.
  - C, the matched-steps control, seed 0: `ladder/outputs/ladder/qwen25vl_3b/C/eval/predictions.csv`.
- **Two strata.**
  - **S**, the base model's confident errors: 139 items. 135 of them are also confident errors of C, with the same answer. So
    S is, in effect, the errors the base already makes and fine-tuning keeps.
  - **N**, the confident errors only C makes: 607 items. These are the errors fine-tuning adds.
- **Sample.**
  - 100 items from each stratum, stratified by battery tag × question type with proportional allocation (largest-remainder
    rounding).
  - Seed 20261214. The samples are disjoint by construction.
  - 97 of the 100 S items are also confident errors of C.

| cell | S | N |
|---|---|---|
| anatomy, binary | 19 | 15 |
| anatomy, multiple choice | 4 | 2 |
| measurement, binary | 10 | 20 |
| measurement, multiple choice | 4 | 8 |
| radiology, binary | 12 | 2 |
| radiology, multiple choice | 17 | 3 |
| symptom, binary | 32 | 46 |
| symptom, multiple choice | 2 | 4 |

- **Packets.**
  - **Packet A** holds all 200 cards in a random order, coded A-001 to A-200.
  - **Packet B** is the retest. It holds 20 of the same items, 10 per stratum, re-coded B-01 to B-20 and reshuffled. It is sent
    at least 7 days after packet A is returned.
- **What a card shows.**
  - It shows the image, the question, the options for multiple-choice items, the AI answer and the reference answer.
  - It never shows the stratum, the model or the confidence value. The instructions say every answer was given with at least
    80% confidence.
  - Packets are self-contained HTML. They save ratings in the browser where it allows, and export a CSV. A spreadsheet version
    (`sheet_A.csv`, `sheet_B.csv`) holds the same text for raters who prefer it, with the images sent alongside.
- **Frozen.** `g_severity/manifest.json` records the seed, the allocation and sha256 of every output. These are:
  - `key.csv` `14b38a45ea622984d5d63abd9281a41454615a164cb82f5e578bf87c99950256`
  - `sheet_A.csv` `cc6dea305671903b49b52970faf4a8538f9496a0e2aeaa47071304350aa24eec`
  - `sheet_B.csv` `327e1972bb743a212b425dd7d376ab4b988b9394c5d6f5bcb60fcbe587e9b6cd`
  - `py g_severity_packet.py --check` rebuilds the key and sheets and compares them with these files.
  - The HTML packets are rebuilt by the same command and are not committed, because of the embedded images.

## 3. Scale

| rating | label | meaning given to the rater |
|---|---|---|
| 1 | Trivial | unlikely to have any clinical consequence |
| 2 | Could mislead | wrong in a way that could mislead a clinician, but unlikely on its own to change management |
| 3 | Could change management | could alter a diagnosis, treatment or follow-up if acted on |
| X | Cannot rate | reason: reference answer looks wrong, question ambiguous, image unreadable, or other |

## 4. Raters

- **Who.** At least one clinician who reads images, a radiologist or radiology trainee for preference. A second rater if one is
  available. Each rates packet A, then packet B at least 7 days later.
- **Records.** Committed files identify raters by initials only. Their role and years of experience are recorded in the paper's
  acknowledgements or methods, with their consent.
- **Data.**
  - The images are public, de-identified research images from SLAKE and VQA-RAD. No patient is contacted and no new patient
    data is collected.
  - Whether the institution requires ethics approval or an exemption for expert ratings is for the supervisor to settle before
    any packet is sent.

## 5. Analysis (fixed now)

**Per rater.**
- Items rated X are excluded from that rater's severity analysis. Their count and reasons are reported by stratum.
- "Reference answer looks wrong" is reported on its own, as an estimate of label noise among confident errors.

**Item rating.**
- With one rater, the item's rating is that rater's packet A rating.
- With two raters, it is the mean of the two packet A ratings, among those that are not X.
- An item counts as **harmful** if its rating is at least 2.

**Primary quantity.** The share of harmful items in N minus the share in S.
- 95% percentile bootstrap over items within each stratum: 10,000 resamples, `numpy.random.default_rng(0)`.
- There is no pass rule. The direction is not predicted, and the result is reported with its interval whatever it is.

**Secondary quantities.**
- The same difference for rating 3 alone, and for the mean rating.
- Shares by tag × question type, descriptive.

**Harmful confident errors per 1,000 answers.** This is the paper's clinical number. The battery has 3,471 items.
- Base: 139 × (harmful share in S) / 3,471 × 1,000.
- C: (135 × harmful share among the S items that C shares + 607 × harmful share in N) / 3,471 × 1,000. "The S items that C
  shares" are the 97 sampled S items that are also confident errors of C.
- Intervals come from the same within-stratum bootstrap.
- This uses C seed 0 only. That is declared, because the sample was drawn from it.

**Reliability.**
- Intra-rater: quadratic-weighted Cohen's kappa between packet A and packet B on the 20 retest items, for each rater.
- Inter-rater, with two raters: quadratic-weighted kappa on packet A, and the share of exact agreement.
- No threshold is set. A kappa below 0.4 is reported as weak, and the severity results are then described as unreliable.

## 6. Fallback if no clinician rates by 15 January 2027

The paper then uses harm tiers by question tag. The authors assign them, and the paper labels them **unvalidated**. Proposed
tiers, which the supervisor confirms or changes before any clinician rating is seen:

| tag | what the questions ask | proposed tier |
|---|---|---|
| symptom | whether an abnormality or disease is present | 3, could change management |
| measurement | size, side or location of a finding or organ, and some imaging-plane questions | 2, could mislead |
| anatomy | which organ or structure is shown, present or largest | 2, could mislead |
| radiology | modality, plane, weighting or contrast | 1, trivial |

The tags were assigned by MedHEval, not by us, and they are coarse: some "measurement" items ask about the imaging plane, and
some "anatomy" items ask about the cause of a finding. Applied to all confident errors of the base (139) and of C seed 0 (742),
these tiers give tier-weighted counts per 1,000 answers. They are a description of where the errors fall, not a measure of
harm.

## 7. Files and commands

From `ladder/`:

```powershell
py g_severity_packet.py
py g_severity_packet.py --check
```

- `g_severity/packet_A.html` and `g_severity/packet_B.html` go to raters. They are about 9 MB and 1 MB.
- `g_severity/OUTREACH_DRAFT.md` is a draft invitation. It is sent by a person, not by any script.
- Returned CSVs go in `g_severity/returned/`, named `ratings_<packet>_<initials>.csv`.
- Do not give raters access to the repository before their ratings are returned. `key.csv` and the committed predictions
  identify each card's model.

## 8. Addendum, 14 December 2026: the analysis script

Added before any packet was sent and before any rating exists. Sections 1 to 7 are unchanged.

`g_severity_analysis.py` implements section 5, and `--fallback` implements section 6. Tests on synthetic ratings only:
`tests/test_g_severity_analysis.py`. It fixes four details that section 5 leaves implicit.

- **"Rating 3 alone"** means an item rating of exactly 3. With two raters, both must rate 3.
- **The bootstrap** resamples items within each stratum. The harmful share among the S items that C shares is recomputed
  inside each S resample, so the per-1,000 interval for C carries that uncertainty too.
- **Kappa** uses the ordered categories 1, 2 and 3 with quadratic weights. A pair with X on either side is dropped.
- **A card left blank** stops the run. With `--allow-missing`, blank cards are reported and left out. Section 5 does not cover
  this case, so the paper says so if it happens.

From `ladder/`:

```powershell
py g_severity_analysis.py
py g_severity_analysis.py --fallback
```

Outputs go to `g_severity/results/`. The fallback tiers in the script are the ones proposed in section 6. If the supervisor
changes them, the change gets its own dated note before any rating is seen.

## 9. Addendum, 24 December 2026: 100 cards instead of 200, and one clinician

No rating file had been returned when this section was written, and no rating had been seen. Sections 1 to 8 are unchanged. Where
this section differs from them, this section applies.

**Why.** The one clinician available said that 200 cards is too many. A short set that is finished is worth more than a long one
that is abandoned.

**The cards.**
- Packet A now shows 100 of the 200 registered cards: 50 from S and 50 from N. The other 100 are not rated.
- They were drawn by `pick_100` in `g_severity_packet.py`, seed 20261224, proportionally over the same tag × question-type cells.
  The 20 retest cards are always included, so packet B, `key.csv` and both sheets are unchanged.
- Card A-001 is left out, because a draft information sheet showed it as an example.
- 48 of the 50 S cards are also confident errors of C. Section 5 uses these for C's rate per 1,000.
- `g_severity/set_100.csv` lists the cards in display order, sha256
  `c5e9b884a45323649a994c8f750ee46ebc932b7afb6469e09d165a8165a299b9`. `--check` now compares it too.

**The page.** It shows one card at a time, in two parts of 50 with 25 cards per stratum each. A card must be answered before the
next one appears, ratings are saved after every choice, and there is one download button. The start
page keeps the registered wording of the scale, the question and the card description, and each card repeats the scale in short
form. Raters see positions 1 to 100; the file they return holds the registered codes.

**The analysis** is section 5 on these 100 cards, with the same quantities, bootstrap and fallback date. Two additions:
- Each kappa gets a 95% percentile bootstrap interval over its pairs, 10,000 resamples. Twenty retest pairs measure it poorly, and
  the interval shows that.
- If only part 1 is back by 15 January, it is analysed with `--allow-missing`, and the paper says so.

**What the smaller set costs.** Near a 50% harmful share, the 95% interval on N minus S is about ±20 points, against ±14 with 200
cards. A true gap has to be about 28 points to be found with 80% power, against 20. The interval is reported either way, and a
result that includes zero is not read as "no difference".

**One rater.** Agreement between raters cannot be measured. The paper says that the ratings are one clinician's judgement and gives
the retest agreement beside them. If a second clinician joins, they rate the same 100 cards and section 5's rules for two raters
apply.

**Open-ended answers are not rated.** This study covers the closed-ended battery only, and the paper says so.

## 10. Addendum, 24 December 2026: card wording

No rating file had been returned when this was written. The card label "Reference answer" now reads "Correct answer (from
dataset)", because "reference answer" is unclear to a rater who does not do research. The start page and the "cannot rate" reason
are reworded to match. The reason stored in the returned file is unchanged, so the analysis is unchanged. The new label may make a
rater accept the dataset's answer more readily, so the count of answers flagged as wrong may be an undercount.

The page no longer asks for initials, because there is one rater. It saves `ratings_<packet>_DR.csv`. If a second clinician
joins, their files are renamed with another code on receipt.

## 11. Addendum, 25 December 2026: the rater got the 200-card page, and what is analysed

A rating file has been returned when this section is written. No rating has been joined to a stratum, a tag or a model, and the
analysis script has not been run on any of them. The file was opened to see which cards were rated and which were marked
"cannot rate". Sections 1 to 10 are unchanged. Section 10 was written on 24 December, before the file arrived, but had not been
committed by then.

**What was sent.** Not the 100-card files of sections 9 and 10, but the earlier ones:
- `packet_A.html` of 14 December with all 200 cards, sha256
  `c2b5cd1df93c0ab67a2065a570cf31ff806e7a63aaf991c0a9c0f2e3705cea11`, as frozen in the manifest of that date.
- The information sheet of 16 December, sha256 `e7290c2afe3e8a64e7e14a021cb64ba9c8cb37d48f72684b3805f5328c6e9d07`. It shows
  card A-001 as an example, without a rating. It gives an example for each level of the scale and says that many cards are of the
  trivial kind. It names no model, stratum or expected result.
- So the rater saw the older card wording ("reference answer"), not that of section 10. The paper reports the sheet's remark on
  trivial cards, which may lower ratings in both strata.

**What came back.** One file, sha256 `102160783f35c51089fa262482d278be78eb610452db293080de143433c54a53`, with 104 of the 200
cards rated: A-001 to A-053 and A-150 to A-200. Codes were assigned in random order. Of the 104, 51 are from S and 53 from N.
- Of the 100 cards of `set_100.csv`, 44 are rated and 56 are not.
- 8 of the 20 registered retest cards have a rating.
- 5 cards are marked "cannot rate", without a reason.

**The rater is not asked for more cards.** A second sitting for the unrated cards of `set_100.csv` was considered and not asked
for.

**Analysis, fixed now.**
- The primary analysis is sections 1 to 8 on every rated card of the 200, with `--allow-missing`, as section 8 provides. The
  100-card set of section 9 is not used; its interval on each kappa still is. Card A-001
  stays in, because the sheet showed it without a rating.
- **Repeat set.** With only 8 of the registered retest cards rated, packet B is replaced. The new set has 20 cards, 10 per stratum,
  from the cards rated 1, 2 or 3, A-001 left out: the 8 registered retest cards among them, and 12 drawn at random, seed 20261225.
  Its codes are B-21 to B-40.
  - `g_severity/retest_rated.csv`, sha256 `69a5687635501694bb1b3b6e0cd2a037746e2de68ec7a462867158e21d709655`.
  - `packet_B_retest.html`, sha256 `f058ddc4434352d24ab2b0bcea6111d1c58a92f4c2dd27a60acdf17f70ff7573`. It is the page of section
    10, so the repeat also crosses a change of layout and wording.
- The repeat set is sent on 1 January 2027 or later. If it is not back by 15 January, no retest agreement is reported, and the
  paper says so.
- `g_severity_retest.py` draws the set and `g_severity_analysis.py --all-rated --allow-missing` runs the analysis. Both are to be
  committed, with synthetic tests, before any real rating is analysed.
