# R2 memorization check

Written by `py memorization_r2.py table`. Do not edit `verdict.json` by hand.

**Erratum, 6 December 2026.** The verdict rule was revised after the R2 numbers were known. The first rule (9 November) had no
borderline case. A later version (`d0beae86`) called every confidence interval that crossed zero borderline, even with a
negative estimate. The current rule needs a positive estimate and a lower bound within 0.005 of zero. Under it R2 is borderline
(+0.036 [-0.001, +0.069]), with item-specific effects on AUROC and `cw@0.8`.

The DIST500 files cover the training split only.
