"""CPU tests for t_arms_summary.py: which rungs it asks for, how the mean and the LSA seeds 3-4 block are built, and the known-value check.
No data, no model."""
import t_arms_summary as T


def test_plan_covers_the_twelve_arms_with_seed_suffixed_rungs_and_the_lsa_extra_block():
    p = T.plan()
    assert [r for a, s, r in p if a == "DISTC"] == ["DISTC", "DISTCs1", "DISTCs2"]
    assert [r for a, s, r in p if a == "EP10"] == ["EP10", "EP10s1", "EP10s2"]       # not EP1's rungs
    assert [r for a, s, r in p if a == "LSA"] == ["LSA", "LSAs1", "LSAs2"]
    assert [(a, s, r) for a, s, r in p if a.endswith("_seeds3-4")] == [("LSA_seeds3-4", 3, "LSAs3"), ("LSA_seeds3-4", 4, "LSAs4")]
    assert [r for a, s, r in p if a == "M1REG"] == ["M1REG", "M1REGs1", "M1REGs2"]
    assert len({r for _, _, r in p}) == len(p) == 12 * 3 + 2


def rec(arm, seed, rung, cw, acc=0.66, conf=0.7, auroc=0.7):
    return {"arm": arm, "seed": seed, "rung": rung, "n": 3471, "cw08": cw, "acc": acc, "conf": conf, "auroc": auroc}


def test_mean_row_follows_each_regular_arm_and_excludes_the_seed_3_4_block():
    recs = [rec("LSA", s, T.rung_name("LSA", s), c) for s, c in zip((0, 1, 2), (0.0193, 0.0248, 0.0230))]
    recs += [rec("LSA_seeds3-4", s, T.rung_name("LSA", s), 0.5) for s in (3, 4)]
    t = T.assemble(recs)
    assert list(t.columns) == T.COLUMNS
    lsa = t[t.arm == "LSA"]
    assert list(lsa.seed) == [0, 1, 2, "mean"]
    assert abs(float(lsa[lsa.seed == "mean"].cw08.iloc[0]) - (0.0193 + 0.0248 + 0.0230) / 3) < 1e-6      # the 0.5s are not in it
    assert lsa[lsa.seed == "mean"].rung.iloc[0] == "LSA,LSAs1,LSAs2"
    ext = t[t.arm == "LSA_seeds3-4"]
    assert list(ext.seed) == [3, 4] and "mean" not in set(ext.seed)


def test_known_value_check_reports_matches_and_mismatches_to_the_hundredth():
    ok = [rec("DISTC", s, "x", v / 100) for s, v in zip((0, 1, 2), (5.21, 4.52, 5.07))]
    assert all(c[4] for c in T.check_known(ok))
    bad = T.check_known([rec("M1", 0, "M1", 0.0400)])
    assert len(bad) == 1 and bad[0][4] is False and bad[0][3] == 3.75
    assert T.check_known([rec("M1", 3, "M1s3", 0.04)]) == []             # only seeds 0-2 have known values


def test_mean_row_carries_the_seed_t_interval():
    vals = (0.0193, 0.0248, 0.0230)
    t = T.assemble([rec("LSA", s, T.rung_name("LSA", s), c) for s, c in zip((0, 1, 2), vals)])
    m = t[t.seed == "mean"].iloc[0]
    import statistics
    half = 4.303 * statistics.stdev(vals) / 3 ** 0.5
    assert abs(m.cw08_t_lo - (sum(vals) / 3 - half)) < 1e-6 and abs(m.cw08_t_hi - (sum(vals) / 3 + half)) < 1e-6
    assert t[t.seed == 0].cw08_t_lo.isna().all()                         # seed rows carry no interval


def test_paired_t4_differences_and_the_two_point_bar():
    recs = []
    for arm, vals in {"M1REG": (0.0274, 0.0323, 0.0230), "DISTL4": (0.0383, 0.0389, 0.0418),
                      "LSB": (0.0133, 0.0138, 0.0121), "M1": (0.01, 0.01, 0.01)}.items():
        recs += [rec(arm, s, T.rung_name(arm, s), v) for s, v in zip((0, 1, 2), vals)]
    p = T.paired_t4(recs).set_index(["arm", "baseline"])
    r = p.loc[("M1REG", "DISTL4")]
    assert abs(r.diff_s0 - (0.0274 - 0.0383)) < 1e-9 and bool(r.lower_in_all_seeds) and not bool(r.bar_met)
    assert not bool(p.loc[("M1REG", "LSB")].lower_in_all_seeds)
    assert bool(p.loc[("M1", "DISTL4")].bar_met)                          # 2.8 to 3.2 points lower in every seed
    assert len(p) == 4
