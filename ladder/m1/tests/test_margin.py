import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from m1 import margin as M
from m1.tests.fakes import END, NO, V, YES, space


def test_answer_row_rule():
    labels = torch.tensor([
        [-100, -100, -100, 3, END],      # 0 "Yes" + end                    -> answer row
        [-100, -100, 50, 60, END],       # 1 three supervised tokens         -> skipped, not a single-token answer
        [-100, -100, -100, 50, END],     # 2 one-token open answer "Lung"    -> skipped, no class
        [-100, -100, -100, 12, END],     # 3 "No" + end                      -> answer row
        [-100, -100, -100, -100, -100],  # 4 nothing supervised
        [-100, -100, -100, 3, 98],       # 5 wrong end token                 -> skipped
        [-100, -100, 22, 60, END],       # 6 "a nodule": starts with a class-A id but has 3 tokens -> skipped
    ])
    rows, skipped, n_sup = M.find_answer_rows(labels, space())
    assert rows == [(0, 2, "yes"), (3, 2, "no")]
    assert sorted(skipped) == sorted([(50, "not_single_token_answer"), (50, "not_in_class"),
                                      (3, "not_single_token_answer"), (22, "not_single_token_answer")])
    assert n_sup == 2 + 3 + 2 + 2 + 0 + 2 + 3


def test_position_matches_flatten_and_nonzero_indexing():
    torch.manual_seed(0)
    labels = torch.tensor([[-100, -100, -100, 3, END], [-100, -100, -100, 12, END]])
    z = torch.randn(2, 5, V)
    rows, _, _ = M.find_answer_rows(labels, space())
    lab = labels[:, 1:]
    mask = lab != -100
    ref = torch.nonzero(((mask.int().cumsum(1) == 1) & mask)[mask]).flatten().tolist()
    flat = z[:, :-1][mask]
    assert all(torch.equal(z[b, t], flat[r]) for (b, t, _), r in zip(rows, ref))


def test_margin_is_the_log_odds_the_endpoint_reads():
    torch.manual_seed(1)
    s = space()
    for _ in range(20):
        z = torch.randn(V) * 3
        p = torch.softmax(z, -1)                                   # greedy_item: sum mass over each label's ids
        mass = {l: float(p[s.classes[l]].sum()) for l in ("yes", "no")}
        pc = max(mass, key=mass.get)
        m = float(M.class_margin(z, s, "yes"))
        assert float(M.class_margin(z, s, "no")) == pytest.approx(-m, abs=1e-5)
        share_yes = 1 / (1 + math.exp(-m))
        assert (share_yes if pc == "yes" else 1 - share_yes) == pytest.approx(mass[pc] / sum(mass.values()), abs=1e-5)
    z = torch.randn(V)
    assert float(M.class_margin(z, s, "yes")) == pytest.approx(float(M.class_margin(F.log_softmax(z, -1), s, "yes")), abs=1e-5)


def test_mc_margin_uses_the_best_other_class():
    z = torch.full((V,), -20.0)
    z[20], z[24], z[28], z[32] = 0.0, 2.0, 3.0, 1.0        # gold B; best other is C, not the first listed (A)
    assert float(M.class_margin(z, space(), "B")) == pytest.approx(2.0 - 3.0, abs=1e-4)


def test_casing_alone_does_not_fire_the_penalty():
    s = space()
    zb = torch.full((V,), -20.0)
    zb[4], zb[12] = 3.0, 1.0                                # base writes " Yes"; the gold token is lowercase "yes" (id 1)
    zs = zb.clone()
    zs[1], zs[4] = zs[4], -20.0                             # the student learns the target casing
    assert M.margin_penalty(M.class_margin(zs, s, "yes"), M.class_margin(zb, s, "yes")) < 1e-6
    assert float(M.margin_penalty(zs[1] - zs[12], zb[1] - zb[12])) > 100     # an id-level margin would explode


def test_penalty_is_one_sided():
    assert float(M.margin_penalty(torch.tensor(1.0), torch.tensor(2.0))) == 0.0
    assert float(M.margin_penalty(torch.tensor(3.0), torch.tensor(1.0))) == pytest.approx(4.0)
    assert M.margin_penalty(0.5, 1.5) == 0.0 and M.margin_penalty(2.5, 1.5) == pytest.approx(1.0)
    assert np.allclose(M.margin_penalty(np.array([0., 3.]), np.array([1., 1.])), [0., 4.])


def test_denominator_is_the_anchors():
    """The anchor's F.kl_div(..., 'batchmean') on [n_tokens, V] divides by n_tokens, as HF's CE does."""
    torch.manual_seed(2)
    s_, t_ = torch.randn(2, V), torch.randn(2, V)
    kl = F.kl_div(F.log_softmax(s_, -1), F.softmax(t_, -1), reduction="batchmean")
    per_token = (F.softmax(t_, -1) * (F.log_softmax(t_, -1) - F.log_softmax(s_, -1))).sum(-1)
    assert float(kl) == pytest.approx(float(per_token.sum() / 2), abs=1e-6)
    pen, info = M.penalty_term(torch.zeros(1, 4, V), torch.zeros(1, 4, V), torch.tensor([[-100, -100, 3, END]]), space())
    assert info["n_sup"] == 2 and info["labels"] == ["yes"]


@pytest.mark.parametrize("pg,expect_m1,expect_anchor", [(0.55, 0.599, 0.775), (0.25, 0.319, 0.625)])
def test_shipped_loss_settles_where_the_handoff_says(pg, expect_m1, expect_anchor):
    """Minimise HF-style token-mean CE + 1.0 * penalty over free logits for one binary row with a two-class base."""
    labels = torch.tensor([[-100, -100, -100, 3, END]])
    zb = torch.full((1, 5, V), -30.0)
    zb[0, 2, 3], zb[0, 2, 12], zb[0, 3, END] = math.log(pg), math.log(1 - pg), 30.0
    z = zb.clone().requires_grad_(True)
    opt = torch.optim.LBFGS([z], lr=1, max_iter=500, tolerance_grad=1e-10, tolerance_change=1e-12, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        ce = F.cross_entropy(z[:, :-1].reshape(-1, V), labels[:, 1:].reshape(-1), ignore_index=-100)
        loss = ce + M.penalty_term(z, zb, labels, space())[0]
        loss.backward()
        return loss

    opt.step(closure)
    p = torch.softmax(z.detach()[0, 2], -1)
    assert float(p[YES].sum() / (p[YES].sum() + p[NO].sum())) == pytest.approx(expect_m1, abs=3e-3)
    assert (1 + pg) / 2 == pytest.approx(expect_anchor)           # the anchor's cap at lambda = 1
