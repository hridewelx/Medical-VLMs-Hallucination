"""Train-vs-held-out memorization check for the R2 arm (500 items x 2 passes, PathVQA-heavy).

Same question as the S1000 check, asked on the arm where the confidence shift is large: is the
adapter more confident / more accurate on the PathVQA closed items it trained on than on closed
items whose images never appear in any training draw? R0 (the stock model) is the difficulty
control, so the estimand is the difference-in-differences against R0, not the raw gap.

Nothing here edits the S1000 scripts or their outputs. It imports their helpers
(build_memorization_sets, memorization_table, run_memorization_eval) and writes only to
outputs/ladder/qwen25vl_3b/memorization_R2/.

The original R2 seed-0 adapter was deleted, so the check needs a retrain. The retrain goes into a
SEPARATE rung, R2RT (configs/memorization_r2.json: same n, seed, ratio, epochs as R2), so the
committed R2/ train.json and eval outputs are never overwritten. R2RT draws exactly the same 500
items as R2 (select_rung depends on n, seed and ratio, not on the rung name); `verify` proves it.

Order of work (CPU = no GPU):

  1. python memorization_r2.py build  --config configs/ladder_all.json          CPU
  2. python run_rung.py --config configs/memorization_r2.json --rung R2RT --seed 0 --skip-eval
  3. python memorization_r2.py verify --config configs/ladder_all.json          CPU  (gate A)
  4. python memorization_r2.py eval --run R0   --config configs/ladder_all.json         GPU
     python memorization_r2.py eval --run R2RT --config configs/ladder_all.json         GPU
  5. python memorization_r2.py table  --config configs/ladder_all.json          CPU  (verdict)
  Optional gate B, ~15-25 min GPU, reruns the battery for R2RT only (no consistency/verbalised):
     python run_rung.py --config configs/memorization_r2.json --rung R2RT --seed 0 --skip-train \
         --set run_consistency=false --set run_verbalised=false
     python memorization_r2.py verify --config configs/ladder_all.json

Extra evaluations (T3-0 at the other lambdas). `eval --run <rung>` also accepts any rung that has saved adapter weights
(for example DISTL025). It evaluates that adapter on the same items.csv and writes greedy_<rung>.jsonl,
predictions_<rung>.csv and run_info_<rung>.json next to the existing files; it never overwrites R0, R2RT or the two
files written by memorization_train_eval.py (DIST500anch, DIST500off_base). `table` still reads only R0 and R2RT.
The items are the R2 draw (seed 0), so only seed-0 adapters of arms trained on R2's draw (R2, DIST*, DISTL*) are checked
against their own training items.

PRE-DECLARED RULES. These constants are fixed before any R2RT prediction exists. Change them
now, or not at all.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import add_import_paths, setup
import build_memorization_sets as B
from memorization_table import METRICS, REPS, SEED, metrics
from metrics_primary import fit_temperature_fast

ARM = "R2"                    # the committed draw whose training items are checked
RETRAIN = "R2RT"              # the rung the retrained adapter lives in
MODELS = ["R0", RETRAIN]
OUT = "memorization_R2"
SAMPLE_SEED = 0
PROTECTED = ("DIST500anch", "DIST500off_base")    # tags written by memorization_train_eval.py; not rung names

# Gate A: the retrain must reproduce the committed R2 seed-0 run.
EXACT_KEYS = ["n_train", "epochs", "optimizer_steps", "first_ids", "composition", "pool_sha256"]
LOSS_TOL = {"first_epoch_loss": 0.01, "last_epoch_loss": 0.02}    # about half the seed-to-seed spread (0.04)
# Gate B (optional): battery behaviour of the retrain against the committed R2 eval.
BATTERY_T_TOL = 0.10          # |delta T_nll|; committed R2 seeds span 2.22-2.35
BATTERY_PRED_AGREE = 0.97     # share of battery items with the same constrained answer

# Verdict rules, on the difference-in-differences (R2RT gap minus R0 gap), image-cluster bootstrap.
WORK_ORDER_CONF_GAP, WORK_ORDER_ACC_GAP = 0.10, 0.10   # the original raw-gap rule, kept for comparison only
MEM_CONF_DID = 0.05           # DiD(conf) CI above 0 AND point >= this: memorization signature
BORDERLINE_EPS = 0.005        # borderline level: point > 0 and lo > -EPS; a null-straddling negative point is not borderline
SECONDARY = ["auroc", "cw08"]  # item-specific sharpening shows up here first (it did for S1000)
METRIC_LABEL = {"auroc": "AUROC", "cw08": "cw@0.8"}


def extra(ap):
    ap.add_argument("step", choices=["build", "verify", "eval", "table"])
    ap.add_argument("--run", help="eval only: R0 = stock model, R2RT = retrained adapter, or any rung with saved adapter "
                                  "weights (e.g. DISTL025)")


def run_adapter(paths, run):
    """The adapter folder for an `eval --run` name: R2RT, or any rung with a saved adapter. R0 has none (it is the stock
    model) and the two tags written by memorization_train_eval.py are refused so their committed files are never overwritten."""
    assert run and re.fullmatch(r"[A-Za-z0-9_]+", run), f"--run {run!r} is not a rung name"
    assert run != "R0", "R0 is the stock model and has no adapter"
    assert run not in PROTECTED, f"{run} is written by memorization_train_eval.py; use the rung name of the adapter instead"
    return paths.rung(run)[2]


# ---------------------------------------------------------------- build (CPU)
def cmd_build(paths):
    mem = paths.model / OUT
    pool = B.load_pool(paths)
    draws = B.reconstruct_draws(pool, paths.model)          # also asserts every draw matches its train.json
    used = {r["image_path"] for d in draws.values() for r in d}
    train = [r for r in draws[ARM] if r["source"] == "PathVQA" and B.closed(r)]
    n_yes = sum(B.is_yes(r) for r in train)
    match = {"yes": n_yes, "no": len(train) - n_yes}
    held = B.heldout_pool(pool, used)
    sample = B.stratified_sample(held, match, SAMPLE_SEED)

    assert len(train) > 0 and len(sample) == len(train)
    assert sum(B.is_yes(r) for r in sample) == n_yes
    assert not ({r["image_path"] for r in train} & {r["image_path"] for r in sample}), "train/held-out share an image"
    assert not ({r["pool_id"] for r in train} & {r["pool_id"] for r in sample}), "train/held-out share an item"
    assert not ({r["image_path"] for r in sample} & used), "held-out image appears in a training draw"

    rows = [B.item_row(r, "train") for r in train] + [B.item_row(r, "heldout") for r in sample]
    mem.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(mem / "items.csv", index=False)
    summary = {"arm": ARM, "retrain_rung": RETRAIN, "sample_seed": SAMPLE_SEED, "match": match,
               "draw_size": len(draws[ARM]), "used_images": len(used),
               "heldout_pool": B.covariate(held), "train": B.covariate(train), "heldout": B.covariate(sample)}
    (mem / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2)); print("wrote", mem / "items.csv")


# ---------------------------------------------------------------- verify (CPU)
def cmd_verify(paths):
    a = json.loads((paths.rung(ARM)[0] / "train.json").read_text(encoding="utf-8"))
    b_path = paths.rung(RETRAIN)[0] / "train.json"
    assert b_path.exists(), f"{b_path} not found; run the R2RT retrain first"
    b = json.loads(b_path.read_text(encoding="utf-8"))
    ok = True
    for k in EXACT_KEYS:
        same = a.get(k) == b.get(k)
        ok &= same
        print(f"{'ok  ' if same else 'FAIL'} {k}: committed {a.get(k)!r:.60} | retrain {b.get(k)!r:.60}")
    for k, tol in LOSS_TOL.items():
        d = abs(a[k] - b[k]); same = d <= tol
        ok &= same
        print(f"{'ok  ' if same else 'FAIL'} {k}: committed {a[k]:.4f} | retrain {b[k]:.4f} | |delta| {d:.4f} (tol {tol})")
    print("GATE A (train.json):", "PASS" if ok else "FAIL")

    pa, pb = paths.rung(ARM)[3] / "predictions.csv", paths.rung(RETRAIN)[3] / "predictions.csv"
    if not pb.exists():
        print("GATE B (battery): not run (optional); see the module docstring"); return ok
    A = pd.read_csv(pa).set_index("uid"); Bp = pd.read_csv(pb).set_index("uid")
    assert set(A.index) == set(Bp.index), "R2RT battery eval covers different items than R2"
    Bp = Bp.loc[A.index]
    agree = float((A.pred_c == Bp.pred_c).mean())
    t_a = fit_temperature_fast(A.conf_norm.values, A.correct_c.values)
    t_b = fit_temperature_fast(Bp.conf_norm.values, Bp.correct_c.values)
    gate_b = agree >= BATTERY_PRED_AGREE and abs(t_a - t_b) <= BATTERY_T_TOL
    print(f"GATE B (battery): pred_c agreement {agree:.4f} (>= {BATTERY_PRED_AGREE}) | T_nll {t_a:.2f} vs {t_b:.2f} "
          f"(tol {BATTERY_T_TOL}) -> {'PASS' if gate_b else 'FAIL'}")
    return ok and gate_b


# ---------------------------------------------------------------- eval (GPU)
def cmd_eval(cfg, paths, args):
    assert args.run, "--run R0, --run R2RT or --run <rung with a saved adapter> is required for eval"
    add_import_paths(paths)
    import torch
    from e0.model import Runner
    from e0.passes import run_pass
    from run_memorization_eval import e0_config

    mem = paths.model / OUT
    items = pd.read_csv(mem / "items.csv").to_dict("records")
    img_paths = {r["image_key"]: str(paths.pool / r["image_path"]) for r in items}
    for p in img_paths.values():
        assert Path(p).exists(), f"missing image {p}"
    e0_items = [{"uid": r["uid"], "source": r["source"], "qid": r["qid"], "img_name": Path(r["image_path"]).name,
                 "image_key": r["image_key"], "question": r["question"], "question_type": "binary",
                 "gold": r["gold"], "options": None, "chance": 0.5, "cause": "memorization_check",
                 "subtype": "closed_binary", "modality": None, "location": None} for r in items]
    ecfg = e0_config(cfg)
    adapter = None
    if args.run == "R0":
        runner = Runner(ecfg, img_paths)
    else:
        from adapter_runner import AdapterRunner
        adapter = run_adapter(paths, args.run)
        assert (adapter / "adapter_model.safetensors").exists(), f"{adapter} has no weights; retrain with weights kept"
        runner = AdapterRunner(ecfg, img_paths, adapter)
    runner.load()
    G = run_pass(mem / f"greedy_{args.run}.jsonl", e0_items, runner.greedy_item)
    d = pd.DataFrame(items).set_index("uid").join(pd.DataFrame(G.values()).set_index("uid"), how="inner")
    assert len(d) == len(items), f"{len(d)} predictions for {len(items)} items"
    d["correct_c"] = (d.pred_c == d.gold).astype(int)
    d["format_fail"] = d.pred.isna().astype(int)
    d["model"] = args.run
    d = d.reset_index()
    d.to_csv(mem / f"predictions_{args.run}.csv", index=False)
    info = {"run": args.run, "n": len(d), "adapter": str(adapter) if adapter else None, "dtype": str(runner.dtype),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "acc": round(float(d.correct_c.mean()), 4), "conf": round(float(d.conf_norm.mean()), 4)}
    (mem / f"run_info_{args.run}.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(d.groupby("split").agg(n=("uid", "size"), acc=("correct_c", "mean"), conf=("conf_norm", "mean")).round(4).to_string())


# ---------------------------------------------------------------- table + verdict (CPU)
def excludes_zero(t):
    return t[1] > 0 or t[2] < 0


def verdict(raw, did, raw_ci=None):
    """raw: {metric: R2RT train-minus-held-out gap}. did: {metric: (point, lo, hi)} for R2RT minus R0."""
    read = {}
    for k in ("conf", "acc", *SECONDARY):
        t = did[k]
        read[k] = ("null (interval includes 0)" if not excludes_zero(t)
                   else f"excludes 0: {'higher' if t[0] > 0 else 'lower'} on trained items, relative to R0")
    conf_t = did["conf"]
    secondary = [k for k in SECONDARY if excludes_zero(did[k])]
    if conf_t[1] > 0 and conf_t[0] >= MEM_CONF_DID:
        headline = "MEMORIZATION SIGNATURE: confidence is raised on trained items beyond R0's offset. Section 8 must be rewritten, not softened."
    elif secondary and conf_t[1] <= 0 and conf_t[1] > -BORDERLINE_EPS and conf_t[0] > 0:
        headline = ("BORDERLINE ON LEVEL: confidence DiD "
                    f"{conf_t[0]:+.3f} [{conf_t[1]:+.3f}, {conf_t[2]:+.3f}]; "
                    "item-specific " + "/".join(METRIC_LABEL[k] for k in secondary)
                    + " effect excludes zero.")
        raw_gap = f"{raw['conf']:+.4f}"
        if raw_ci and "conf" in raw_ci:
            lo, hi = raw_ci["conf"]
            raw_gap += f" [{lo:.4f}, {hi:.4f}]"
        read["conf"] = f"borderline (DiD interval includes 0; raw gap {raw_gap})"
    elif any(excludes_zero(did[k]) for k in ["conf", *SECONDARY]):
        headline = ("NO CONFIDENCE INFLATION ON TRAINED ITEMS, BUT AN ITEM-SPECIFIC EFFECT ON "
                    + "/".join(k for k in ["conf", *SECONDARY] if excludes_zero(did[k]))
                    + ". Report it; the title cannot say 'not a memory effect'.")
    else:
        headline = "NULL AT 2 REVISITS: no interval excludes 0 on conf, AUROC or confident-wrong."
    return {"headline": headline, "reads": read,
            "work_order_raw_rule_memorization": bool(raw["conf"] > WORK_ORDER_CONF_GAP and raw["acc"] > WORK_ORDER_ACC_GAP),
            "work_order_raw_gaps": {"conf": round(raw["conf"], 4), "acc": round(raw["acc"], 4)}}


def cmd_table(paths):
    mem = paths.model / OUT
    frames = {}
    for m in MODELS:
        p = mem / f"predictions_{m}.csv"
        assert p.exists(), f"{p} not found; run `eval --run {m}`"
        d = pd.read_csv(p); assert d.uid.is_unique, f"{m}: duplicate uids"; frames[m] = d.set_index("uid")
    base = frames["R0"]
    for m in MODELS[1:]:
        x = frames[m]
        assert set(x.index) == set(base.index), f"{m} covers different items"
        x = x.loc[base.index]
        for c in ("split", "image_key", "gold"):
            assert x[c].equals(base[c]), f"{m}: {c} differs from R0"
    wide = base[["split", "image_key", "gold"]].copy()
    for m in MODELS:
        x = frames[m].loc[wide.index]
        wide[f"conf_{m}"], wide[f"ok_{m}"] = x.conf_norm.values.astype(float), x.correct_c.values.astype(int)
        assert np.isfinite(wide[f"conf_{m}"]).all(), f"{m}: non-finite conf_norm"
    sizes = wide.groupby("split").size().to_dict()
    assert sizes["train"] == sizes["heldout"], f"unequal splits {sizes}"
    mix = {s: tuple(int(v) for v in (wide[wide.split == s].gold.eq(g).sum() for g in ("yes", "no"))) for s in sizes}
    assert mix["train"] == mix["heldout"], f"class mix differs {mix}"
    assert not (set(wide[wide.split == "train"].image_key) & set(wide[wide.split == "heldout"].image_key))

    splits = ["train", "heldout"]
    point = {(m, s): metrics(wide.loc[wide.split == s, f"conf_{m}"], wide.loc[wide.split == s, f"ok_{m}"])
             for m in MODELS for s in splits}
    rng = np.random.default_rng(SEED)
    idx = {s: np.flatnonzero(wide.split.values == s) for s in splits}
    groups = {s: [idx[s][wide.image_key.values[idx[s]] == u] for u in np.unique(wide.image_key.values[idx[s]])]
              for s in splits}
    vals = {(m, s, k): [] for m in MODELS for s in splits for k in METRICS}
    gaps = {(m, k): [] for m in MODELS for k in METRICS}
    did = {k: [] for k in METRICS}
    for _ in range(REPS):
        pick = {s: np.concatenate([groups[s][i] for i in rng.integers(0, len(groups[s]), len(groups[s]))]) for s in splits}
        rep = {m: {s: metrics(wide[f"conf_{m}"].values[pick[s]], wide[f"ok_{m}"].values[pick[s]]) for s in splits}
               for m in MODELS}
        for m in MODELS:
            for s in splits:
                for k in METRICS:
                    vals[(m, s, k)].append(rep[m][s][k])
            for k in METRICS:
                gaps[(m, k)].append(rep[m]["train"][k] - rep[m]["heldout"][k])
        for k in METRICS:
            did[k].append(gaps[(RETRAIN, k)][-1] - gaps[("R0", k)][-1])

    ci = lambda a: tuple(float(v) for v in np.nanpercentile(np.asarray(a, float), [2.5, 97.5]))
    rows = []
    for m in MODELS:
        for s in splits:
            rec = {"model": m, "split": s, "n": point[(m, s)]["n"]}
            for k in METRICS:
                lo, hi = ci(vals[(m, s, k)])
                rec.update({k: round(point[(m, s)][k], 4), f"{k}_lo": round(lo, 4), f"{k}_hi": round(hi, 4)})
            rows.append(rec)
    grows, raw, did_pt, raw_ci = [], {}, {}, {}
    for m in MODELS:
        for k in METRICS:
            lo, hi = ci(gaps[(m, k)])
            g = point[(m, "train")][k] - point[(m, "heldout")][k]
            grows.append({"metric": k, "contrast": m, "gap": round(g, 4), "lo": round(lo, 4), "hi": round(hi, 4),
                          "note": "train minus held-out; image-cluster bootstrap"})
            if m == RETRAIN:
                raw[k] = g
                raw_ci[k] = (lo, hi)
    for k in METRICS:
        lo, hi = ci(did[k])
        g = (point[(RETRAIN, "train")][k] - point[(RETRAIN, "heldout")][k]
             - point[("R0", "train")][k] + point[("R0", "heldout")][k])
        did_pt[k] = (g, lo, hi)
        grows.append({"metric": k, "contrast": f"DiD ({RETRAIN} - R0)", "gap": round(g, 4), "lo": round(lo, 4),
                      "hi": round(hi, 4), "note": "difference-in-differences; positive = larger gap than R0"})
    pd.DataFrame(rows).to_csv(mem / "memorization_table.csv", index=False)
    pd.DataFrame(grows).to_csv(mem / "memorization_gaps.csv", index=False)
    v = verdict(raw, did_pt, raw_ci)
    (mem / "verdict.json").write_text(json.dumps(v, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(pd.DataFrame(rows).to_string(index=False)); print()
    print(pd.DataFrame(grows).to_string(index=False)); print()
    print(json.dumps(v, indent=2))


def main():
    cfg, paths, args = setup("R2 train-vs-held-out memorization check", extra)
    if args.step == "build": cmd_build(paths)
    elif args.step == "verify": sys.exit(0 if cmd_verify(paths) else 1)
    elif args.step == "eval": cmd_eval(cfg, paths, args)
    else: cmd_table(paths)


if __name__ == "__main__":
    main()
