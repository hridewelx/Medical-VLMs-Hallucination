"""A2: temperature against how far the adapter moved. Uses only adapters that exist on disk.

||B A||_F^2 = trace((B^T B)(A A^T)) with both factors r x r, so the large product is never formed.
The norm is summed over all LoRA modules and multiplied by scale = lora_alpha / r (from adapter_config.json).
Spearman is reported on ARM means, not runs, because seeds inside an arm are not independent.

    python a2_update_norm.py --root ladder/outputs/ladder/qwen25vl_3b --temps <temperature_xfit_table.csv> --out out/a2
Open the temperature CSV first and set --run-col / --t-col if the names differ (the script lists the columns).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from common import RUN_ROOT


def load_tensors(path: Path) -> dict:
    try:
        from safetensors.numpy import load_file

        return load_file(str(path))
    except Exception:  # bf16 cannot be read by the numpy backend
        from safetensors.torch import load_file as load_t

        return {k: v.float().numpy() for k, v in load_t(str(path)).items()}


def lora_update_norm(tensors: dict, scale: float) -> float:
    total = 0.0
    n_pairs = 0
    for k, A in tensors.items():
        if "lora_A" not in k:
            continue
        kb = k.replace("lora_A", "lora_B")
        if kb not in tensors:
            continue
        A64, B64 = np.asarray(A, np.float64), np.asarray(tensors[kb], np.float64)
        total += float(np.trace((B64.T @ B64) @ (A64 @ A64.T)))
        n_pairs += 1
    if n_pairs == 0:
        raise ValueError("no lora_A / lora_B pairs found")
    return (scale ** 2 * total) ** 0.5


def arm_of(run: str) -> str:
    m = re.fullmatch(r"(.+?)s[12]", run)
    return m.group(1) if m else ("C" if run in ("C1", "C2") else run)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(RUN_ROOT))
    ap.add_argument("--temps", default=None)
    ap.add_argument("--run-col", default="run")
    ap.add_argument("--t-col", default="T_nll")
    ap.add_argument("--out", default="out/a2")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for d in sorted(p for p in Path(a.root).iterdir() if p.is_dir()):
        w = d / "adapter" / "adapter_model.safetensors"
        cfg = d / "adapter" / "adapter_config.json"
        if not (w.exists() and cfg.exists()):
            continue
        c = json.loads(cfg.read_text())
        scale = c["lora_alpha"] / c["r"]
        rows.append({"run": d.name, "arm": arm_of(d.name), "r": c["r"], "lora_alpha": c["lora_alpha"],
                     "update_norm": lora_update_norm(load_tensors(w), scale)})
    df = pd.DataFrame(rows)
    print(f"{len(df)} adapters with weights found")
    if df.empty:
        raise SystemExit("no adapters on disk; see step0_audit.py for what to retrain")
    if a.temps:
        t = pd.read_csv(a.temps)
        if a.run_col not in t or a.t_col not in t:
            raise SystemExit(f"columns in {a.temps}: {list(t.columns)}; pass --run-col and --t-col")
        df = df.merge(t[[a.run_col, a.t_col]].rename(columns={a.run_col: "run", a.t_col: "T"}), on="run", how="left")
        arm = df.groupby("arm")[["update_norm", "T"]].mean().dropna()
        from scipy.stats import spearmanr

        if len(arm) >= 4:
            rho, p = spearmanr(arm["update_norm"], arm["T"])
            print(f"Spearman on {len(arm)} arm means: rho = {rho:.2f} (descriptive; p = {p:.3f})")
        arm.to_csv(out / "a2_arm_means.csv")
    df.to_csv(out / "a2_update_norms.csv", index=False)
    print(df.round(3).to_string(index=False))
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        if "T" in df:
            g = df.groupby("arm")[["update_norm", "T"]].mean().dropna()
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.scatter(np.log(g["update_norm"]), np.log(g["T"]))
            for arm_, r in g.iterrows():
                ax.annotate(arm_, (np.log(r["update_norm"]), np.log(r["T"])), fontsize=7)
            ax.set(xlabel="log LoRA update norm", ylabel="log temperature T")
            fig.tight_layout()
            fig.savefig(out / "a2_logT_vs_lognorm.png", dpi=160)
    except Exception as e:  # noqa: BLE001
        print("plot skipped:", e)
    print("Descriptive only. Learning rate, epochs, steps and mix all vary across arms; do not call this a law.")


if __name__ == "__main__":
    main()
