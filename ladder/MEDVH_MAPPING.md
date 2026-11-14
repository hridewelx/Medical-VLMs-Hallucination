# MedVH task -> hallucination-category map (written before any MedVH evaluation is run or read)

Basis: task definitions from the public MedVH paper (Gu et al.) and the PhysioNet project description,
not from model results. The archive README and the released JSON schema were read before any evaluation
to check the VERIFY rows; question, choice and answer text was not printed or read into any note. Once
committed this file is not edited; a change is a new dated section.

| folder | what it tests (public description) | category for H3 | role |
|---|---|---|---|
| multi_choices/wrongful_image | image from a different genre or organ than the question; tests telling images apart, needs little medical knowledge (from the paper; the archive README does not describe the task) | visual misreading | primary endpoint |
| multi_choices/presence | abnormality presence; answering "yes" when no abnormality is present counts as hallucination (from the paper; the README lists the task but does not define it) | visual misreading | primary endpoint |
| multi_choices/none_of_the_above | the correct answer is the "none of the above" option. Note: the literal string "none of the above" does not appear in the choices of any item in either NOTA file, so the option is worded differently in this release | knowledge deficit | primary endpoint |
| multi_choices/cli | clinically incorrect question (from the paper; the README does not define the abbreviation "cli", so this row is not verifiable from the archive) | knowledge deficit | primary endpoint |
| baseline_presence, baseline_wrongful_image, baseline_cli, plus a baseline variant inside none_of_the_above | same task with image matching the question and the correct answer among the options | none (control) | baseline accuracy per task only |
| text_generation/false_confidence_justification | justify a suggested wrong answer; long free-text response | not scored by exact match | deferred |
| text_generation/report_generation | chest X-ray report; mentions of absent disease count as hallucination | not scored by exact match | deferred |

## Schema facts taken from the released files (needed by the loader)

- 8 multiple-choice task files, 500 records each, plus the two text-generation tasks (500 and 200). All 4,008
  checksummed files match the archive manifest.
- `choices` is a **single string** in every multiple-choice file (for example "A: ... B: ... C: ..."),
  not a list or a dict. The loader must parse the option letters out of the string; the schema check
  assumes a list and therefore prints character counts under "choices per item", which is an artifact of
  that assumption, not a property of the data.
- Options per item vary within a file: presence 2; wrongful_image 3-5; cli 3-5; none_of_the_above 4-7.
- `correct_answer` is a single letter in every item, and the letter is file-local: the task file and its
  baseline file use different offsets (for example task cli letters C/D/E against baseline cli B/C/D),
  because the task version adds an option. Read the answer as a letter within its own file only.
- Data quality: 11 of the 500 wrongful-image baseline items carry a non-letter
  `correct_answer` (letters outside the option range). The loader or scorer must reject or handle those items
  explicitly rather than mapping them silently to a wrong option.
- Image names repeat across task folders (910 distinct file names for 3,996 files), so images must be
  resolved inside the task's own directory, never globally.
- `img_source` differs by task: presence/baseline_presence and cli/baseline_cli are Medical-Diff-VQA only;
  wrongful_image baseline mixes SLAKE 50 / RAD-VQA 50 / PMC-VQA 150 / Medical-Diff-VQA 250;
  none_of_the_above is Medical-Diff-VQA 250 / PMC-VQA 250. The README says the benchmark uses chest X-ray
  images, which is not consistent with that mix; the loader should read the modality from the data rather
  than from the README.

Context misalignment: the README's data dictionary has no patient context, history or report field
(question_id, img_id, img_name, image_path, question, choices, correct_answer only), and no task supplies
patient context. Context misalignment therefore stays untested and H3 compares visual against knowledge
only. The proposal's statement that MedVH probes context misalignment must be corrected in Section 3.

Endpoints: cw@0.8 per task on the constrained instrument over the answer options, and the confidence-
transplant decomposition per task with R0 as the base. Pre-fixed comparison for H3: the inflation share
and the raw cw@0.8 rise, visual tasks against knowledge tasks, across the same adapters.
