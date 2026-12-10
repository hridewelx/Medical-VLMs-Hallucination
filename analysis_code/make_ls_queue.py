"""T3-LS: write the six matched-cap label-smoothing runs (LSA* at the lambda = 1 cap, LSB* at the best-lambda cap).

Run from the repository root, after t3_cap_check.py has given p_bar and the T3 sweep has given the best lambda:

    py analysis_code/make_ls_queue.py --p-bar 0.551 --best-lam <best lambda from T3> [--ladder-dir ladder]
    py ladder/run_queue.py --jobs queue_T3_LS.json --greedy-only --dry-run

It writes ladder/queue_T3_LS.json (6 jobs, kind "labelsmooth", seeds 0/1/2, R2's 500-item draw) and ladder/configs/T3_LSB.json
(and T3_LSA.json only if it is missing; the committed one has seeds 0-4 and is left alone). It never overwrites an existing
queue or config. It does not change make_t_configs.py, which rewrites every queue when run.

The cap. The KL anchor's minimiser puts at most c = (1 + lam * p_bar) / (1 + lam) on the gold answer (t3_cap_check.py, T3 in the
master plan). Label smoothing is matched to the same c.

Epsilon and K. Under the usual convention the gold target is (1 - eps) + eps / K, so eps = (1 - c) * K / (K - 1), where K is the
number of answer classes: K = 2 for yes/no, K = 4 for the A-D multiple-choice letters (train_labelsmooth.py --mc-letters). The
training script takes c directly (--cap c); eps is printed here only so it can be reported. Remaining mass (1 - c) goes only to
the other valid answer tokens: the other class's case variants for yes/no, the other letters for multiple choice, equally. Nothing
goes to the rest of the vocabulary, because conf_norm renormalises over the valid answer tokens.
Rows whose gold is not a yes/no or letter answer (open-ended pool items) keep ordinary one-hot cross-entropy: the cap applies to
answer rows only, as does p_bar (binary training items).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from cap import cap

BASE = {"model": "qwen25vl_3b", "pool_ratio": {"SLAKE": 0.10}}


def eps_for(c, k):
    return (1.0 - c) * k / (k - 1)


def names(stem):
    return [stem, f"{stem}s1", f"{stem}s2"]


def jobs_for(stem, c):
    return [{"config": f"configs/T3_{stem}.json", "rung": rung, "seed": seed, "kind": "labelsmooth", "extra": ["--cap", f"{c:.4f}"]}
            for seed, rung in enumerate(names(stem))]


def config_for(stem):
    d = dict(BASE)
    d.update({"seeds": [0, 1, 2], "rungs": {n: 500 for n in names(stem)}})
    return d


def committed_cap(ladder_dir, rung):
    """The --cap an existing queue_T3.json already uses for this rung, or None."""
    q = Path(ladder_dir) / "queue_T3.json"
    if not q.exists():
        return None
    for job in json.load(open(q)):
        if job.get("rung") == rung and job.get("kind") == "labelsmooth":
            ex = job.get("extra", [])
            return float(ex[ex.index("--cap") + 1]) if "--cap" in ex else None
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ladder-dir", default="ladder")
    ap.add_argument("--p-bar", type=float, required=True, help="mean base gold probability on the binary training items (t3_cap_check.py prints P_BAR=)")
    ap.add_argument("--best-lam", type=float, required=True, help="lambda with the lowest mean cw@0.8 among 0.25, 0.5, 1, 2, 4 (the pre-registered choice)")
    ap.add_argument("--k-binary", type=int, default=2)
    ap.add_argument("--k-mc", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true", help="print the table, write nothing")
    a = ap.parse_args()
    if not 0.0 < a.p_bar < 1.0:
        ap.error("--p-bar must be in (0, 1)")
    if a.best_lam <= 0:
        ap.error("--best-lam must be positive")
    if abs(a.best_lam - 1.0) < 1e-9:
        ap.error("the best lambda is 1 (DIST500): LSB would repeat LSA. Only one cap is matched; run LSA alone and say so.")

    caps = {"A": ("1", float(cap(1.0, a.p_bar))), "B": (f"{a.best_lam:g}", float(cap(a.best_lam, a.p_bar)))}
    print(f"p_bar = {a.p_bar}   K(yes/no) = {a.k_binary}   K(mc letters) = {a.k_mc}")
    print(f"{'arm':4} {'lambda':>7} {'cap c':>8} {'eps (K=%d)' % a.k_binary:>11} {'eps (K=%d)' % a.k_mc:>11}  leftover mass on the other class (yes/no)")
    for tag, (lam, c) in caps.items():
        print(f"LS{tag:<2} {lam:>7} {c:8.4f} {eps_for(c, a.k_binary):11.4f} {eps_for(c, a.k_mc):11.4f}  {1 - c:.4f}")
    old = committed_cap(a.ladder_dir, "LSA")
    if old is not None and abs(old - round(caps["A"][1], 4)) > 1e-4:
        print(f"WARNING: queue_T3.json already runs LSA at cap {old}, but p_bar = {a.p_bar} gives {caps['A'][1]:.4f}. "
              f"LSA and LSB must use the same p_bar. Use the p_bar that produced {old}, or say that LSA used another one.")
    if a.dry_run:
        return

    ldir = Path(a.ladder_dir)
    (ldir / "configs").mkdir(parents=True, exist_ok=True)
    for tag in caps:
        p = ldir / "configs" / f"T3_LS{tag}.json"
        if p.exists():
            print("kept existing", p)
        else:
            p.write_text(json.dumps(config_for(f"LS{tag}")) + "\n"); print("wrote", p)
    qp = ldir / "queue_T3_LS.json"
    if qp.exists():
        raise SystemExit(f"{qp} exists; not overwriting. Delete it first if you mean to regenerate.")
    jobs = []
    for tag, (_, c) in caps.items():
        jobs += jobs_for(f"LS{tag}", c)
    qp.write_text(json.dumps(jobs, indent=2) + "\n")
    print(f"wrote {len(jobs)} jobs to {qp}. Jobs whose rung is already evaluated are skipped by run_queue.py.")


if __name__ == "__main__":
    main()
