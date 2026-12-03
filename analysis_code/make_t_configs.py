"""Write the configs and the command queues for the cheap training tests (T1, T2, T3, T3-LS, T4/M1).

Run from the repository root:   python analysis_code/make_t_configs.py --ladder-dir ladder
It writes ladder/configs/T*.json in the same style as configs/control.json, configs/lr_low.json and
configs/distill.json, and four queues in the repository's own format:

    ladder/queue_T1.json   anchor at the control's setting
    ladder/queue_T2.json   epoch sweep on R2's draw
    ladder/queue_T3.json   anchor weight sweep and matched-cap label smoothing
    ladder/queue_T4.json   the T4 variant chosen by the A1/A12 diagnosis (M1)

Run them with the repository's own runner, from the repository root:

    python ladder/run_queue.py --jobs queue_T1.json --dry-run

Arm names (never C1 or C2, which are the control's seed folders):
  T1  DISTC, DISTCs1, DISTCs2          anchor at the control's setting (100 items, 10 epochs)
  T2  EP1*, EP10*                      epoch sweep on R2's 500-item draw (EP2 is R2 itself)
  T3  DISTL025*, DISTL05*, DISTL2*, DISTL4*   anchor weight sweep at R2's setting (lambda = 1 is DIST500)
  LS  LSA*, LSB*                       matched-cap label smoothing (needs --p-bar, see t3_cap_check.py)
  T4  M1, M1s1, M1s2                   one-sided margin penalty at R2's setting, weight 0.10 (matched, dated note)

Job kinds used by ladder/run_queue.py: "rung" (default), "draw", "distill", "labelsmooth", "margin".
The labelsmooth and margin kinds were added to ladder/run_queue.py for this file; they forward
"--cap <c>" and "--margin-weight <w>" from extra. Seeds 1 and 2 get the suffix s1 and s2, as in the
existing runs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from cap import cap, lam_for_cap

BASE = {"model": "qwen25vl_3b", "pool_ratio": {"SLAKE": 0.10}}


def names(stem):
    return [stem, f"{stem}s1", f"{stem}s2"]


def cfg(stem, n_items, **extra):
    d = dict(BASE)
    d.update({"seeds": [0, 1, 2], "rungs": {n: n_items for n in names(stem)}})
    d.update(extra)
    return d


def jobs_for(config_name, stem, kind=None, extra=None):
    out = []
    for seed, rung in enumerate(names(stem)):
        job = {"config": f"configs/{config_name}", "rung": rung, "seed": seed}
        if kind:
            job["kind"] = kind
        if extra:
            job["extra"] = list(extra)
        out.append(job)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ladder-dir", default="ladder")
    ap.add_argument("--p-bar", type=float, default=None, help="mean base gold probability on the training items (from t3_cap_check.py)")
    ap.add_argument("--best-lam", type=float, default=None, help="best lambda from the sweep, for the second label-smoothing cap")
    a = ap.parse_args()
    cdir = Path(a.ladder_dir) / "configs"
    cdir.mkdir(parents=True, exist_ok=True)
    queues = {"T1": [], "T2": [], "T3": [], "T4": []}

    def write(name, d):
        (cdir / name).write_text(json.dumps(d))

    # T1: anchor at the control's setting
    write("T1_distc.json", cfg("DISTC", 100, epochs=10))
    queues["T1"] += jobs_for("T1_distc.json", "DISTC", kind="distill")

    # T2: epoch sweep on R2's draw. EP10 needs checkpoints at epochs 1, 2, 5, 10: check train_rung.py for a save-every option
    write("T2_ep1.json", cfg("EP1", 500, epochs=1))
    write("T2_ep10.json", cfg("EP10", 500, epochs=10))
    queues["T2"] += jobs_for("T2_ep1.json", "EP1") + jobs_for("T2_ep10.json", "EP10")

    # T3: anchor weight sweep at R2's setting
    for lam, stem in [(0.25, "DISTL025"), (0.5, "DISTL05"), (2, "DISTL2"), (4, "DISTL4")]:
        fn = f"T3_{stem}.json"
        write(fn, cfg(stem, 500))
        queues["T3"] += jobs_for(fn, stem, kind="distill", extra=["--kl-weight", f"{lam:g}"])

    # T3-LS: matched-cap label smoothing, p_bar from t3_cap_check.py
    if a.p_bar:
        caps = {"A": float(cap(1.0, a.p_bar))}
        if a.best_lam:
            caps["B"] = float(cap(a.best_lam, a.p_bar))
        print(f"T3-LS: matched-cap label smoothing, p_bar = {a.p_bar}")
        for tag, c in caps.items():
            stem = f"LS{tag}"
            fn = f"T3_{stem}.json"
            write(fn, cfg(stem, 500))
            queues["T3"] += jobs_for(fn, stem, kind="labelsmooth", extra=["--cap", f"{c:.4f}"])
    else:
        print("T3-LS skipped: rerun with --p-bar (and --best-lam) after t3_cap_check.py")

    # T4: one variant at R2's setting. M1 (one-sided margin penalty) is selected by A1/A12; the weight is
    # fixed at 1.0 in the pre-registration (a term swap at the anchor's weight, not a sweep).
    write("T4_m1.json", cfg("M1", 500))
    queues["T4"] += jobs_for("T4_m1.json", "M1", kind="margin", extra=["--margin-weight", "0.1"])

    total = 0
    for name, jobs in queues.items():
        qp = Path(a.ladder_dir) / f"queue_{name}.json"
        qp.write_text(json.dumps(jobs, indent=2) + "\n")
        total += len(jobs)
        print(f"wrote {len(jobs):2d} jobs to {qp}")
    print(f"configs in {cdir}; {total} jobs in total")


if __name__ == "__main__":
    main()
