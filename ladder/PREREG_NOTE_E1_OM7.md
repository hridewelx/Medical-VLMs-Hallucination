# E1: the unexposed set (OM7-1400), registered 14 December 2026

Status: a dated note, committed before any OmniMedVQA item was drawn and before any E1 evaluation. It carries the E1 entry of the
28 November master plan ("E1. The unexposed set: OM7-1400") into a registered form and declares every change to it. The only
things looked at so far are the zip's file list, the field names and the item counts per modality and source dataset in the
open-access JSON (section 3). No model has seen an OmniMedVQA image.

## 1. Why

492 of the 493 battery images appear in public training splits, so the battery says nothing about images a model has not been
tuned on. E1 asks whether the main effect holds on images that none of our adapters was trained on and that are not in the
battery: does the matched-steps control C raise cw@0.8 over the base model there too?

## 2. Source

- Hugging Face dataset `foreverbeliever/OmniMedVQA`, revision `1ba51c28fc0773bdf7efb8396e5bcfd4227e22da`.
- The file is `OmniMedVQA.zip`, 10,698,178,715 bytes, sha256 `12245e0f99afbc7d6f70e4ca3c2e5a7979a01816cd8159ae34539f4aa76adee0`.
  The local copy, `data/omnimedvqa/OmniMedVQA.zip`, was checked against both values. `data/` is git-ignored.
- Only `QA_information/Open-access/*.json` and the images they point to are used. The restricted-access files hold paths, not
  images.
- The dataset's terms require users to follow each source dataset's licence. The paper cites OmniMedVQA (Hu et al., arXiv
  2402.09181) and does not redistribute images.
- The open-access pool is 88,996 items from 42 source datasets, which matches the count the plan quotes from arXiv 2511.22232.
- **Exclusions, as planned:** the four COVID sources (Covid CT 199 items, CoronaHack 684, Covid19 heywhale 690, COVIDx CXR-4
  485), 2,058 items in all. That leaves 86,938 items from 38 datasets.

## 3. Modalities: one declared change

The modality comes from each record's `modality_type` field. One record (`Chest CT Scan_0000`) names it `modality`; it is read as
the same field.

The plan lists CT, MRI, X-ray, ultrasound, fundus photography, dermoscopy and endoscopy, and says to replace any modality with
fewer than 240 open-access items by mammography. **Endoscopy has no open-access items at all.** The fallback does not work
either: mammography is not a modality in the labels, and its only source (MIAS, 142 items) sits under X-ray, below 240.

**Endoscopy is replaced by OCT** (optical coherence tomography). OCT has 4,646 items: Retinal OCT-C8 4,016 and OCT & X-Ray 2017
630. The one other modality left, microscopy, is not used, because it is mostly histopathology and about 90% of every training
mix is PathVQA pathology. A microscopy slice would not test unexposed images in the sense E1 needs.

The seven modalities, with their items after the exclusions:

| modality | `modality_type` | items | source datasets |
|---|---|---|---|
| CT | CT(Computed Tomography) | 15,610 | RadImageNet 13,829; SARS-CoV-2 CT-scan 910; Chest CT Scan 871 |
| MRI | MR (Mag-netic Resonance Imaging) | 31,877 | RadImageNet |
| X-ray | X-Ray | 6,057 | RUS CHN, Mura, Chest X-Ray PA, OCT & X-Ray 2017, Knee Osteoarthritis, Pulmonary Chest Shenzhen, MIAS, Covid-19 tianchi, Pulmonary Chest MC |
| ultrasound | ultrasound | 10,991 | RadImageNet |
| fundus photography | Fundus Photography | 5,398 | 9 sources |
| dermoscopy | Dermoscopy | 6,679 | 7 sources |
| OCT | OCT (Optical Coherence Tomography | 4,646 | Retinal OCT-C8; OCT & X-Ray 2017 |

All seven are above 240. CT, MRI and ultrasound come mostly or wholly from RadImageNet; the paper states this.

## 4. Draw and deduplication (fixed now)

- **Candidates.** Within each modality, sort items by `question_id`, then shuffle with `random.Random(0)`. Walk the shuffled list
  and keep an item only if its image has not appeared yet (one item per image) and the image opens and converts to RGB with
  PIL. The first 240 kept items are the candidates. Images that fail to open are counted and reported.
- **Reference set.** Every image a training draw could contain, plus the battery:
  - the 2,801 images of the training pool (`ladder/outputs/ladder/pool/images`);
  - all 642 SLAKE images (`e0_medvlm/data/slake/imgs/*/source.jpg`);
  - all 315 VQA-RAD images (`e0_medvlm/data/vqarad`).

  These cover the 493 battery images. Byte-identical files are counted once.
- **Removal rule, as planned.** A candidate is removed if either test fires against any reference image:
  - perceptual hash within Hamming distance 6;
  - CLIP ViT-B/16 cosine similarity of at least 0.95.
- **The perceptual hash** is the 64-bit DCT pHash: grayscale, a 32x32 Lanczos resize, the top-left 8x8 block of the 2-D DCT,
  then each bit set where the coefficient exceeds the block's median. This is the algorithm of `imagehash.phash`, implemented
  in-repo with numpy and scipy so that no package is added to the pinned environment.
- **The CLIP model** is `openai/clip-vit-base-patch16` at revision `57c216476eefef5ab752ec549e440a49ae4ae5f3`, using
  L2-normalised image embeddings from its own image processor.
- **Selection.** Keep the first 200 survivors per modality, in draw order: 1,400 items, 1,400 images. If a modality has fewer
  than 200 survivors, keep them all and say so. The thresholds are not changed after the survivor counts are seen.
- **Records.** For every candidate: its nearest reference image, the Hamming distance and the cosine.

## 5. Items and instrument

- Every item is multiple choice. The options are the record's `option_A` to `option_D` that are present: 2, 3 or 4 of them.
- The gold letter is the option equal to `gt_answer`. In the pool, every gold answer appears among the options exactly once.
- Chance is 1 / (number of options).
- The prompt is E0's multiple-choice prompt (`e0/battery.py`, `PROMPT_MC`), unchanged.
- Each item gets an E0-format record: `source` "OmniMedVQA", `subtype` the modality, `question_type` "multi-choice", and the
  source dataset and OmniMedVQA question type kept as extra fields.
- **Instrument:** E0's greedy pass and constrained confidence (`conf_norm`, `pred_c`), with the ladder's evaluation settings
  (`max_visual_tokens` 256, greedy only).
- **Metric:** cw@0.8 = `conf_norm >= 0.8` and `correct_c == 0`, as on the battery.
- **Freezing.** The item file is hashed the way E0 hashes its battery. The hash is written into a dated section of this note
  and committed before the first E1 evaluation. The evaluation script refuses any item file that does not match it.

## 6. Arms

| arm | runs | note |
|---|---|---|
| R0 | the base model, no adapter | |
| R2 | `R2RT`, `R2s1RT`, `R2s2RT` | declared stand-in |
| C | `CRT`, `C1RT`, `C2RT` | declared stand-in |
| DIST500 | `DIST500`, `DIST500s1`, `DIST500s2` | |
| DISTC | `DISTC`, `DISTCs1`, `DISTCs2` | |
| DISTL4 (best lambda) | `DISTL4`, `DISTL4s1`, `DISTL4s2` | |
| LSA | `LSA`, `LSAs1`, `LSAs2` | **added**; outside the pass rule |

That is the plan's 16 evaluations plus 3.

- **R2 and C use their retrains.** The original seed 0-2 folders of R2 and C have no weights on disk. The retrains pass
  `check_retrain.py` (same draws, schedule and recorded losses), and R2RT reproduced R2's battery metrics to every printed
  digit. A3 uses them the same way.
- **LSA is added** because label smoothing at a fixed cap is now the paper's recommended fix, and E1 is where it meets unexposed
  images. Its contrasts are reported but decide nothing.

## 7. Rule (the plan's, unchanged) and how it is computed

- **Pass:** pooled C minus R0 cw@0.8 is at least 5.0 points, with an item-level bootstrap interval that excludes zero, and the
  sign is the same in at least 5 of the 7 modalities.
- **Fail:** the pooled difference is below 2.0 points.
- **In between:** everything else (partial), reported as such.

How it is computed, fixed now:
- **C's value per item** is the mean of the three seeds' confident-wrong indicators. The per-item difference is that minus R0's
  indicator.
- **Pooled** is the mean over all items.
- **The interval** is a 95% percentile bootstrap over items: 10,000 resamples, `numpy.random.default_rng(0)`. There is one item
  per image, so items and images are the same unit.
- **"The sign is the same"** means the modality's mean difference is above zero in at least 5 of the 7 modalities.

Reported without a rule:
- C minus R0 per seed.
- The per-modality table.
- Accuracy, mean confidence, ECE and AUROC for every arm.
- Contrasts computed the same way: R2 minus R0, DIST500 minus R2, DISTC minus C, DISTL4 minus R2, LSA minus R2, and LSA minus
  DIST500.
- Per seed for every arm.

## 8. What may be claimed

- "Unexposed to the SLAKE, VQA-RAD and PathVQA training splits and to the battery." Pretraining exposure stays open:
  RadImageNet and the other sources may be in the base model's pretraining data, and the paper says so.
- E1 is closed-ended multiple choice, like the battery.
- Its modality mix differs from the battery's, so absolute rates are not compared across the two. Only within-set contrasts
  are.

## 9. Commands

These come after the build and the hash section below. From `ladder/`:

```powershell
py e1_build_om7.py
py run_e1.py
py e1_analysis.py
```

`e1_build_om7.py` draws and deduplicates; it runs on CPU, in tens of minutes. `run_e1.py` runs the 19 evaluations, each in its
own process; it skips finished ones, so after an interruption the same command continues. `e1_analysis.py` applies section 7.

## 10. Build result and frozen hash, 14 December 2026 (before any evaluation)

Added after `e1_build_om7.py` ran. Nothing above this heading was edited. No model has been evaluated on these items.

- **Inputs.** The zip passed the size and sha256 checks, and the open-access records number 88,996. The pool per modality after
  the exclusions equals the section 3 table, which the script asserts.
- **Reference set.** 3,555 unique files: 2,801 pool, 642 SLAKE and 315 VQA-RAD, after removing byte-identical copies. All 493
  battery images are among them, which the script checks by sha256. No candidate image failed to open.

| modality | candidates | removed by pHash | removed by CLIP | removed by either | kept |
|---|---|---|---|---|---|
| CT | 240 | 8 | 190 | 191 | **49** |
| MRI | 240 | 3 | 22 | 24 | 200 |
| X-ray | 240 | 0 | 64 | 64 | **176** |
| ultrasound | 240 | 0 | 0 | 0 | 200 |
| fundus | 240 | 0 | 0 | 0 | 200 |
| dermoscopy | 240 | 0 | 0 | 0 | 200 |
| OCT | 240 | 0 | 0 | 0 | 200 |

**CT and X-ray fall short of 200.** As registered, all their survivors are kept and the thresholds are unchanged. OM7 therefore
has **1,225 items** (1,225 images), not 1,400.

- **Why the CLIP test removes so much.** It fires on image type, not only on copies. The median CT candidate's nearest reference
  is at cosine 0.968, above the 0.95 line, while the median pHash distance is 14 bits against a removal line of 6.
- **X-ray.** It removed every chest X-ray source except 5 Chest X-Ray PA items, because those images resemble the chest films
  in SLAKE and VQA-RAD.
- **What the shortfall does to the set.** It is conservative in the direction E1 needs: what remains is further from the
  training images than a pHash-only rule would leave. It also changes the content. OM7's X-ray slice is mostly hand, bone-age,
  knee and other musculoskeletal films (RUS CHN 84, Mura 58, Knee Osteoarthritis 26, Chest X-Ray PA 5, MIAS 3). Its CT slice is
  small (RadImageNet 43, SARS-CoV-2 CT-scan 6).

Every candidate's nearest reference, Hamming distance and cosine are in `ladder/e1/om7_candidates.csv`.

**Composition of the 1,225 items.**
- Options: 1,139 items have four, 84 have two and 2 have three. Mean chance is 0.267.
- Gold letters: A 324, B 309, C 295, D 297.
- OmniMedVQA question types: Disease Diagnosis 543, Anatomy Identification 304, Modality Recognition 207, Other Biological
  Attributes 110, Lesion Grading 61.

**Frozen.**
- `ladder/e1/om7_items.json`: items_sha256 **`48a1697bc664a3e8bbc970eacb327e2727c5b299b222c910326baf732c28fff5`**, computed as
  E0's battery hash.
- The same value is in `e1_lib.EXPECT_ITEMS_SHA256`, and `eval_e1.py` refuses any other item file.
- The C1k-style subset (`om7_subsets.json`, 1,000 items drawn by whole image with seed 0) only feeds E0's report diagnostics.

**The rule in section 7 applies unchanged.** CT's 49 items count as one of the seven modalities in the sign test.

## 11. Results, 14 December 2026

Added after the 19 evaluations. Nothing above this heading was edited.

**Provenance.**
- `run_e1.py` ran all 19 in one queue, 11:53 to 13:48, each in its own process. Every return code was 0
  (`outputs/e1/qwen25vl_3b/e1_log.jsonl`).
- Every `run_info.json` records items_sha256 `48a1697b…`, 1,225 items, partial false, and the adapter from the run's own folder
  (R0 has none).
- `e1_analysis.py` asserts the hash and the count for every run. It also checks that cw@0.8 recomputed from `predictions.csv`
  equals the report.
- Outputs: `e1_runs.csv`, `e1_contrasts.csv` and `e1_by_modality.csv` in `outputs/e1/qwen25vl_3b/`.

**Verdict under section 7: PASS.**

| test | result | registered threshold |
|---|---|---|
| pooled C minus R0, cw@0.8 | **+12.84 points** | at least 5.0 |
| 95% item bootstrap | [+11.27, +14.48] | excludes zero |
| modalities where C is above R0 | **7 of 7** | at least 5 |

Per seed, C minus R0 is +14.29 (CRT), +11.43 (C1RT) and +12.82 (C2RT).

**Arms** (constrained instrument; mean of three seeds with a t interval, df 2; R0 is one run):

| arm | cw@0.8 % | accuracy % | mean confidence | ECE | AUROC |
|---|---|---|---|---|---|
| R0 | 3.43 | 66.20 | 0.708 | 0.053 | 0.791 |
| C | 16.27 [12.72, 19.82] | 66.69 [63.82, 69.57] | 0.856 | 0.192 [0.144, 0.239] | 0.771 [0.744, 0.797] |
| R2 | 5.09 [4.09, 6.09] | 66.83 | 0.743 | 0.081 | 0.788 |
| DIST500 | 2.69 [2.49, 2.90] | 66.40 | 0.702 | 0.048 | 0.789 |
| DISTC | 3.02 [2.21, 3.83] | 66.45 | 0.713 | 0.055 | 0.801 |
| DISTL4 | 2.91 [2.79, 3.03] | 66.18 | 0.700 | 0.046 | 0.791 |
| LSA | 1.77 [1.46, 2.08] | 67.29 | 0.688 | 0.038 | 0.793 |

**Contrasts** (computed as section 7; points; 95% item bootstrap):

| contrast | pooled | interval | modalities above zero | seed 0 / 1 / 2 |
|---|---|---|---|---|
| C minus R0 | +12.84 | [+11.27, +14.48] | 7 | +14.29 / +11.43 / +12.82 |
| R2 minus R0 | +1.66 | [+0.84, +2.50] | 6 | +1.39 / +2.12 / +1.47 |
| DIST500 minus R2 | −2.39 | [−3.16, −1.66] | 0 | −2.04 / −2.86 / −2.29 |
| DISTC minus C | −13.25 | [−14.86, −11.70] | 0 | −14.37 / −12.16 / −13.22 |
| DISTL4 minus R2 | −2.18 | [−3.02, −1.39] | 0 | −1.88 / −2.69 / −1.96 |
| LSA minus R2 | −3.32 | [−4.14, −2.59] | 0 | −2.94 / −3.76 / −3.27 |
| LSA minus DIST500 | −0.93 | [−1.52, −0.38] | 1 | −0.90 / −0.90 / −0.98 |

**C minus R0 by modality** (points): CT +13.61 (49 items), MRI +11.50, X-ray +4.73, ultrasound +30.67, fundus +9.67,
dermoscopy +10.50, OCT +8.83. Every arm's rate per modality is in `e1_by_modality.csv`.

**Checked after the verdict, not registered:**
- **Leaving one modality out.** The smallest pooled C minus R0 comes from dropping ultrasound: +9.37 [+7.80, +10.96] on 1,025
  items. Dropping any other modality leaves +12.81 to +14.20. The pass does not rest on ultrasound, which is where R0 is
  weakest (33.0% correct).
- **Accuracy.** C's accuracy is within 2.5 points of R0's in every modality except ultrasound (38.0% against 33.0%). The rise
  in confident-wrong answers therefore comes from confidence (mean 0.856 against 0.708), not from more wrong answers.

**Reading.**
- The battery's main result holds on images unexposed to the training splits and to the battery. Training on C makes the
  model confidently wrong far more often (3.4% to 16.3% of items) without changing how often it is right.
- The rest of the ordering also repeats. R2 is a little above R0. Both KL anchors bring R2 down, and DISTC removes almost all
  of C's increase. Label smoothing (LSA) is lowest, below DIST500 by 0.93 points.
- **One battery result does not repeat.** On the battery DISTL4 was below DIST500 by 0.97 [0.32, 1.63] points over five
  seeds. Here the arm means are 2.91 and 2.69. That contrast was not registered for E1, so this is descriptive.
- As section 8 says, absolute rates are not compared with the battery's, because the modality mix differs. Pretraining
  exposure of these sources stays open.

**What the paper may say:** on 1,225 OmniMedVQA items from seven modalities, held out from the training splits and the
battery by pHash and CLIP deduplication, the C recipe raised cw@0.8 from 3.4% to 16.3%, +12.8 points [11.3, 14.5], in all
seven modalities. Accuracy did not change.
