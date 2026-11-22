import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import claims_check as C  # noqa: E402

ARMS = ["R1", "R2", "R3", "R4", "C", "S500", "S1000", "RADB500", "RADC500", "LRA500", "LRB500", "DIST500", "DIST2000", "MIX500", "PATH500"]


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def make(tmp, bump=0.0):
    b, m = tmp / "b", tmp / "m"
    b.mkdir(); m.mkdir()
    runs, arms, temp = [], [], [{"rung": "R0", "cw08_scaled": 0.0163}]
    for i, a in enumerate(ARMS):
        names = [a, "C1", "C2"] if a == "C" else [a, a + "s1", a + "s2"]
        hs = []
        for k, n in enumerate(names):
            h1 = 0.04 + 0.01 * (i + 1) + 0.002 * k + (bump if n == "PATH500" else 0)
            hs.append(h1)
            for tau in (0.7, 0.8, 0.9):
                runs.append({"run": n, "arm": a, "tau": tau, "n_items": 3471, "h0": 0.04, "h1": h1})
            temp.append({"rung": n, "cw08_scaled": 0.02 + 0.001 * k})
        tot = sum(hs) / 3 - 0.04
        for tau in (0.7, 0.8, 0.9):
            arms.append({"arm": a, "tau": tau, "total": tot, "total_seed_lo": tot - 0.01, "total_seed_hi": tot + 0.01, "frac": 1.0})
    write(b / "transplant_arms.csv", arms); write(b / "transplant_runs.csv", runs); write(b / "temperature_xfit_table.csv", temp)
    write(b / "claims_holm.csv", [{"claim": "F3 distill raw", "p_holm": 0.014}])
    write(m / "medvh_arms.csv", [{"arm": f"A{i}", "category": "visual"} for i in range(8)])
    return b, m


def test_self_consistent_expectations_pass_and_a_moved_value_fails(tmp_path):
    b, m = make(tmp_path)
    t = C.load_tables(b, m)
    checks = [("arm_cw_mean", "R2", C.evaluate(t, ("arm_cw_mean", "R2", 0, 1))[2], 1e-9),
              ("contrast_raw", "PATH500", "S500", (*C.evaluate(t, ("contrast_raw", "PATH500", "S500", (0, 0, 0, None), 1))[2][:3], None), 1e-9),
              ("count", "arms", 15), ("count", "runs", 45), ("count", "temperature_rows", 46), ("count", "medvh_arms", 8),
              ("count", "battery_items", 3471), ("holm", "F3", 0.014, 1e-9)]
    assert all(C.evaluate(t, c)[0] for c in checks)
    assert not C.evaluate(t, ("count", "runs", 44))[0]                        # a wrong count fails
    t_moved = C.load_tables(*make_in(tmp_path, "moved", bump=0.01))
    assert not C.evaluate(t_moved, checks[1])[0]                              # a generator moved PATH500: the contrast fails


def make_in(tmp, name, bump=0.0):
    d = tmp / name
    d.mkdir()
    return make(d, bump=bump)


def test_share_range_excludes_unresolved_arms(tmp_path):
    b, m = make(tmp_path)
    t = C.load_tables(b, m)
    ok, _, obs = C.evaluate(t, ("share_range", (1.0, 1.0), 1e-9))
    assert ok and obs == (1.0, 1.0)
