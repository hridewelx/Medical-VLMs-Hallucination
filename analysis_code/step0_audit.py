"""Step 0: audit what exists on disk before any later step depends on it.

For every run folder under --root it checks train.json, the adapter weights (gitignored in GitLab),
and eval/predictions.csv with the columns the analyses need. It also prints the GPU and, for missing
adapters, a retrain cost computed from the sec_per_example already recorded in the committed train.json files.

    python step0_audit.py --root ladder/outputs/ladder/qwen25vl_3b --out out/step0
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

import pandas as pd

from common import REQUIRED, RUN_ROOT


def gpu_info() -> str:
    if shutil.which("nvidia-smi") is None:
        return "nvidia-smi not found"
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout.strip()
        return out or "nvidia-smi returned nothing"
    except Exception as e:  # noqa: BLE001
        return f"nvidia-smi failed: {e}"


def arm_of(run: str) -> str:
    m = re.fullmatch(r"(.+?)s[12]", run)
    if m:
        return m.group(1)
    return "C" if run in ("C1", "C2") else run


def audit(root: Path) -> pd.DataFrame:
    rows = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        tj = d / "train.json"
        t = json.loads(tj.read_text()) if tj.exists() else {}
        adapter = d / "adapter"
        weights = [p for p in adapter.glob("*.safetensors")] + [p for p in adapter.glob("*.bin")] if adapter.exists() else []
        pred = d / "eval" / "predictions.csv"
        cols_ok, n_rows = None, None
        if pred.exists():
            head = pd.read_csv(pred)
            n_rows = len(head)
            cols_ok = all(c in head.columns for c in REQUIRED)
        rows.append({
            "run": d.name, "arm": arm_of(d.name),
            "train_json": tj.exists(), "adapter_weights": bool(weights), "adapter_config": (adapter / "adapter_config.json").exists(),
            "predictions": pred.exists(), "pred_rows": n_rows, "pred_columns_ok": cols_ok,
            "n_train": t.get("n_train"), "epochs": t.get("epochs"), "lr": t.get("lr"), "dtype": t.get("dtype"),
            "sec_per_example": t.get("sec_per_example"), "peak_reserved_gb": t.get("peak_reserved_gb"),
            "distill": "distill" in t,
        })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(RUN_ROOT))
    ap.add_argument("--out", default="out/step0")
    a = ap.parse_args()
    root = Path(a.root)
    Path(a.out).mkdir(parents=True, exist_ok=True)

    print("GPU:", gpu_info())
    try:
        import torch

        print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available(),
              "bf16 supported", torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    except Exception as e:  # noqa: BLE001
        print("torch not importable:", e)

    df = audit(root)
    df.to_csv(Path(a.out) / "step0_audit.csv", index=False)
    print(f"\n{len(df)} run folders under {root}")
    print(df[["run", "adapter_weights", "predictions", "pred_columns_ok", "n_train", "epochs", "dtype", "sec_per_example"]]
          .to_string(index=False))

    spe = df["sec_per_example"].dropna()
    if len(spe):
        print(f"\nsec_per_example recorded in train.json: median {spe.median():.2f}, min {spe.min():.2f}, max {spe.max():.2f}")
        print("dtypes recorded:", sorted(df["dtype"].dropna().unique()))
        print("If the dtype is bfloat16 and sec_per_example is well below the proposal's T4 figure (about 0.3 h per 1,000\n"
              "example passes = 1.1 s per example), these runs may already come from your current card. Check the machine\n"
              "history before spending time on the bridge check.")
    sec = float(spe.median()) if len(spe) else 0.61

    need = df[~df["adapter_weights"] & df["n_train"].notna()].copy()
    if len(need):
        need["retrain_hours"] = need["n_train"] * need["epochs"] * sec / 3600 * need["distill"].map({True: 1.34, False: 1.0})
        print("\nruns without adapter weights, with an estimated retrain cost (hours, training only):")
        print(need[["run", "n_train", "epochs", "retrain_hours"]].round(2).to_string(index=False))
        print(f"total if you retrained all of them: {need['retrain_hours'].sum():.1f} h. "
              "Retrain only the 500-item arms; skip R3 and R4.")
    bad = df[(df["predictions"]) & (df["pred_columns_ok"] == False)]  # noqa: E712
    if len(bad):
        print("\nWARNING: predictions.csv without the expected columns:", list(bad["run"]))
    print(f"\nwritten: {Path(a.out) / 'step0_audit.csv'}")


if __name__ == "__main__":
    main()
