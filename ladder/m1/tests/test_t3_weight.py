import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from m1 import t3, weight
from m1.tests.fakes import END, V, space


@pytest.mark.parametrize("lam", [0.25, 1.0, 4.0])
def test_cap_formula_is_the_minimiser_of_ce_plus_lam_kl(lam):
    """Minimise CE + lam*KL(p_base || p_theta) over free logits; the gold token and gold class sit at the caps."""
    torch.manual_seed(1)
    zb = torch.randn(V)
    z = zb.clone().requires_grad_(True)
    lpb = F.log_softmax(zb, -1)
    opt = torch.optim.LBFGS([z], lr=1, max_iter=500, tolerance_grad=1e-12, tolerance_change=1e-14, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        lp = F.log_softmax(z, -1)
        loss = -lp[1] + lam * (lpb.exp() * (lpb - lp)).sum()
        loss.backward()
        return loss

    opt.step(closure)
    labels = torch.tensor([[-100, -100, 1, END]])
    r = t3.answer_position_stats(z.detach()[None, None, :].expand(1, 4, V), zb[None, None, :].expand(1, 4, V),
                                 labels, space(), lam=lam)[0]
    assert r["p_tok_student"] == pytest.approx(r["cap_tok"], abs=1e-4)
    assert r["p_cls_student"] == pytest.approx(r["cap_cls"], abs=1e-4)      # variants included


def test_stats_fields_are_consistent_and_skip_non_answer_rows():
    labels = torch.tensor([[-100, -100, 3, END], [-100, -100, 50, END]])     # second row: no class
    zs, zt = torch.randn(2, 4, V), torch.randn(2, 4, V)
    rows = t3.answer_position_stats(zs, zt, labels, space(), lam=1.0)
    assert len(rows) == 1 and rows[0]["label"] == "yes" and rows[0]["gold"] == 3
    r = rows[0]
    assert r["p_tok_base"] <= r["p_cls_base"] + 1e-9 and r["cap_tok"] <= r["cap_cls"] + 1e-9
    assert r["p_cls_base"] + r["p_oth_base"] + r["p_rest_base"] == pytest.approx(1.0)
    assert 0 < r["share_student"] < 1


def lbfgs_m1_share(pb, lam):
    pb = torch.tensor(pb, dtype=torch.float64)
    zb = pb.log()
    mb = (zb[0] - zb[1]).item()
    z = zb.clone().requires_grad_(True)
    opt = torch.optim.LBFGS([z], lr=1, max_iter=4000, tolerance_grad=1e-12, tolerance_change=1e-14, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = -torch.log_softmax(z, 0)[0] + lam * torch.clamp((z[0] - z[1]) - mb, min=0) ** 2
        loss.backward()
        return loss

    opt.step(closure)
    p = torch.softmax(z.detach(), 0)
    return (p[0] / (p[0] + p[1])).item()


@pytest.mark.parametrize("pb", [[.55, .35, .10], [.25, .65, .10], [.85, .10, .05]])
@pytest.mark.parametrize("lam", [0.1, 1.0])
def test_equilibrium_share_matches_a_numeric_minimiser(pb, lam):
    assert weight.m1_equilibrium_share([math.log(pb[0] / pb[1])], lam)[0] == pytest.approx(lbfgs_m1_share(pb, lam), abs=2e-4)


def test_lambda_one_undershoots_the_anchor_and_matched_lambda_fixes_it():
    pg, po = np.array([.55, .25, .85, .40, .60]), np.array([.35, .65, .10, .50, .30])
    target, m_b = weight.anchor_share(pg, po, 1.0).mean(), np.log(pg / po)
    assert weight.m1_equilibrium_share(m_b, 1.0).mean() < target - 0.05
    lam = weight.matched_lambda(pg, po, 1.0)
    assert 0.02 < lam < 0.5 and weight.m1_equilibrium_share(m_b, lam).mean() == pytest.approx(target, abs=1e-4)


def test_the_hinge_cannot_flip_a_base_error_at_lambda_one_but_the_anchor_can():
    pg, po = np.array([.25]), np.array([.65])
    assert weight.anchor_share(pg, po, 1.0)[0] > 0.5
    assert weight.m1_equilibrium_share(np.log(pg / po), 1.0)[0] < 0.5


def test_matched_lambda_shrinks_when_valid_mass_is_below_one():
    pg = np.clip(np.random.default_rng(0).beta(2.2, 1.8, 232), .02, .97)
    full = weight.matched_lambda(pg, np.clip(1.0 - pg, 1e-3, None))
    low = weight.matched_lambda(pg, np.clip(0.85 - pg, 1e-3, None))
    assert 0.09 < full < 0.12 and low < full
