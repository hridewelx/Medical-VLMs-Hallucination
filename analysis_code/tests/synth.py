"""Synthetic stand-ins for the committed outputs, used only to test that the scripts run and are arithmetically right.
They mimic the predictions.csv columns; they carry no information about the real results."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from common import run_name


def make_battery(n_images=100, per_image=8, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for im in range(n_images):
        for j in range(per_image):
            binary = rng.random() < 0.75
            rows.append({"uid": f"S|{im:04d}|{j}", "image_key": f"img{im:04d}", "question_type": "binary" if binary else "multi-choice",
                         "subtype": rng.choice(["anatomy", "symptom", "measurement", "radiology"]),
                         "question": f"is there a finding {rng.integers(0, 50)} ?",
                         "chance": 0.5 if binary else 0.25})
    df = pd.DataFrame(rows)
    # latent base log-odds of yes with a yes bias; gold from a calibrated link
    z = rng.normal(0.3, 1.3, len(df))
    gold_yes = rng.random(len(df)) < expit(z / 1.5)
    df["z_base"] = z
    df["gold"] = np.where(df.question_type == "binary", np.where(gold_yes, "yes", "no"), rng.choice(list("ABCD"), len(df)))
    df["mc_conf"] = rng.uniform(0.3, 0.9, len(df))
    df["mc_ok"] = rng.random(len(df)) < df["mc_conf"] * 0.8
    return df


def run_from_latent(bat, k=1.0, b=0.0, noise=0.0, seed=1):
    rng = np.random.default_rng(seed)
    df = bat.copy()
    z = k * bat["z_base"].to_numpy() + b + rng.normal(0, noise, len(bat))
    is_bin = (df.question_type == "binary").to_numpy()
    pred = np.where(z >= 0, "yes", "no")
    conf = expit(np.abs(z))
    mc_pred = np.where(df["mc_ok"], df["gold"], "A")
    conf_mc = df["mc_conf"].to_numpy()
    df["pred_c"] = np.where(is_bin, pred, mc_pred)
    df["conf_norm"] = np.where(is_bin, conf, conf_mc)
    df["correct_c"] = (df["pred_c"] == df["gold"]).astype(int)
    df["valid_mass"] = 0.99
    return df.drop(columns=["z_base", "mc_conf", "mc_ok"])


def make_root(tmp: Path, with_adapters=False):
    bat = make_battery()
    root = tmp / "ladder" / "outputs" / "ladder" / "qwen25vl_3b"
    spec = {"R0": (1.0, 0.0), "R2": (1.8, 0.2), "C": (3.0, 0.6), "DIST500": (1.1, 0.05)}
    for arm, (k, b) in spec.items():
        for seed in ([0] if arm == "R0" else [0, 1, 2]):
            name = "R0" if arm == "R0" else run_name(arm, seed)
            d = root / name
            (d / "eval").mkdir(parents=True, exist_ok=True)
            df = run_from_latent(bat, k, b, noise=0.3 if arm != "R0" else 0.0, seed=10 * seed + len(arm))
            df.to_csv(d / "eval" / "predictions.csv", index=False)
            (d / "train.json").write_text(json.dumps({"n_train": 500, "epochs": 2, "lr": 1e-4, "dtype": "torch.bfloat16",
                                                       "sec_per_example": 0.6, "peak_reserved_gb": 10.4}))
            if with_adapters and arm != "R0":
                from safetensors.numpy import save_file
                (d / "adapter").mkdir(exist_ok=True)
                rng = np.random.default_rng(seed + 5)
                scale = {"R2": 1.0, "C": 3.0, "DIST500": 0.5}[arm]
                t = {"base_model.model.layers.0.q_proj.lora_A.weight": rng.normal(size=(4, 16)).astype(np.float32),
                     "base_model.model.layers.0.q_proj.lora_B.weight": (scale * rng.normal(size=(16, 4))).astype(np.float32)}
                save_file(t, str(d / "adapter" / "adapter_model.safetensors"))
                (d / "adapter" / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 8}))
    return root, bat
