"""Synthetic check of the swap decomposition of the coverage-transfer (CT) error. Synthetic data only.

Nothing here reads a run. The only inputs taken from the repository are committed summary numbers used as
simulation settings (the base's accuracy, AUROC and coverage, and the K-fit k, b and residual SD per epoch).

Identity checked (exact, any data):
    r(q) = E_f(q) - E_b(q) = D_ans + D_rank
    D_ans  = (1/n) sum_{T_f} (e_f - e_b)              answer changes inside the fine-tuned top set
    D_rank = (1/n) [sum_{IN} e_b - sum_{OUT} e_b]       base errors of items entering minus leaving
    S      = (1/n) [sum_{IN} rho_b(s) - sum_{OUT} rho_b(s)]   swap cost: the same sums with the base's
             error rate at each item's base coverage position s in place of its actual error
    I      = S - D_rank                                 ranking information (zero in expectation under garbling)
    so r = S - I + D_ans.
Second-order law (no flips, additive symmetric noise on a smooth score):
    S ~= c * E_b''(q) * mu(q)^2,  c = E[xi^2] / (2 E[xi+]^2)  (pi for Gaussian noise), mu = turnover share.

Run:  py analysis_code/sw_synthetic_check.py   (from the repository root; about a minute)

Section 5 (added 16 December 2026, before registration of ladder/PREREG_NOTE_SW_SWAP_DECOMPOSITION.md) repeats
section 2 with the base log-odds spread implied by the committed K fits (SD 1.927: var(z_b) = R^2 resid_sd^2 /
((1 - R^2) k^2)) instead of 1.4. It runs after sections 1 to 4, so their output is unchanged.
"""
import numpy as np
from scipy.special import expit, logit
from scipy.stats import rankdata

rng = np.random.default_rng(20261215)
TAU = 0.8
LT = logit(TAU)


def auroc(score, correct):
    r = rankdata(score)
    n1 = correct.sum(); n0 = len(correct) - n1
    return (r[correct == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def top(conf, m):
    idx = np.argsort(-conf, kind="stable")[:m]
    t = np.zeros(len(conf), bool); t[idx] = True
    return t


def decompose(u_b, e_b, conf_f, e_f, rho_b, q):
    """All terms of the CT error at coverage q. u_b: base confidence score; rho_b: base error prob per item."""
    n = len(u_b); m = int(np.floor(q * n + 0.5))
    Tb = top(u_b, m); Tf = top(conf_f, m)
    IN = Tf & ~Tb; OUT = Tb & ~Tf
    pos = (n - rankdata(u_b, method="ordinal") + 1) / n          # base coverage position, 1/n = most confident
    E_b = e_b[Tb].sum() / n; E_f = e_f[Tf].sum() / n
    d_ans = (e_f[Tf] - e_b[Tf]).sum() / n
    d_rank = (e_b[IN].sum() - e_b[OUT].sum()) / n
    S = (rho_b[IN].sum() - rho_b[OUT].sum()) / n
    core = (e_f[Tf & Tb] - e_b[Tf & Tb]).sum() / n                # the prompt's version: core + IN_f - OUT_b
    alt = core + (e_f[IN].sum() - e_b[OUT].sum()) / n
    mu = IN.sum() / n
    D = ((pos[IN] - q).sum() + (q - pos[OUT]).sum()) / max(IN.sum(), 1)
    return dict(r=E_f - E_b, d_ans=d_ans, d_rank=d_rank, S=S, I=S - d_rank, mu=mu, D_over_mu=D / mu if mu else np.nan,
                id_err=abs((E_f - E_b) - (d_ans + d_rank)), alt_err=abs((E_f - E_b) - alt))


def curvature(u_b, rho_b, q, h=0.02):
    """E_b''(q) = d rho / d q at coverage q, by a local linear fit of rho on position within +-h."""
    n = len(u_b)
    pos = (n - rankdata(u_b, method="ordinal") + 1) / n
    w = np.abs(pos - q) <= h
    return np.polyfit(pos[w], rho_b[w], 1)[0]


# ---------------------------------------------------------------- base model (binary items)
def make_base(n):
    # signed base log-odds for "yes"; chosen-answer score u = |z|; P(correct | u) = expit(a + c u)
    # parameters chosen by a small grid search to match the committed base: acc 0.662, AUROC 0.732, mean confidence
    # 0.728, coverage at 0.8 of 0.352, cw@0.8 of 0.040 (this gives about 0.69, 0.726, 0.732, 0.347, 0.041)
    z = rng.normal(0.5, 1.4, n)
    u = np.abs(z)
    p_corr = expit(-0.4 + 1.2 * u)
    correct = (rng.random(n) < p_corr).astype(int)
    return z, u, p_corr, correct


z, u, pc, cor = make_base(400_000)
print("base: acc %.3f  AUROC %.3f  mean conf %.3f  coverage@0.8 %.3f  cw@0.8 %.4f" % (
    cor.mean(), auroc(u, cor), expit(u).mean(), (u >= LT).mean(), ((u >= LT) & (cor == 0)).mean()))
print("committed base (all items): acc 0.662  AUROC 0.732  mean conf 0.728  coverage 0.352  cw 0.040\n")

# ---------------------------------------------------------------- 1. identity and second-order law, no flips
print("1. No answer changes, ranking garbled by noise: v = u + s*xi (xi unit variance). Population n=400k.")
print("   noise     s     q     mu     S      I      c*E''*mu^2   D/mu  (Gaussian theory: D/mu = pi = 3.14)")
noises = {"gauss": lambda k: rng.standard_normal(k),
          "logistic": lambda k: rng.logistic(0, np.sqrt(3) / np.pi, k),
          "laplace": lambda k: rng.laplace(0, 1 / np.sqrt(2), k)}
cconst = {"gauss": np.pi, "logistic": None, "laplace": 4.0}
for name, draw in noises.items():
    xi = draw(len(u))
    c = np.mean(xi ** 2) / (2 * np.mean(np.maximum(xi, 0)) ** 2)
    for s in (0.15, 0.3, 0.6):
        v = u + s * xi
        for q in (0.35, 0.6):
            d = decompose(u, 1 - cor, v, 1 - cor, 1 - pc, q)
            curv = curvature(u, 1 - pc, q)
            print("   %-8s %.2f  %.2f  %.4f  %.4f  %+.4f  %.4f       %.2f   id_err %.1e" % (
                name, s, q, d["mu"], d["S"], d["I"], c * curv * d["mu"] ** 2, d["D_over_mu"], d["id_err"]))
    print("   (%s: c = %.2f)" % (name, c))

# ---------------------------------------------------------------- 2. K-model settings from the committed fits
print("\n2. K model with flips: z_f = k z + b + sd*eps, eps independent of correctness (pure garbling).")
print("   Settings are seed-0..2 means of the committed EPG fits (k, b, residual SD). Binary items only.")
print("   epoch    k     b    sd   cov_f   cw_f    CT_in  r(CT)   D_ans   S      I      mu    flips  AUROC_f  [base AUROC %.3f]"
      % auroc(u, cor))
settings = {1: (0.894, -0.261, 0.529), 2: (1.270, 0.174, 1.003), 3: (1.591, 0.829, 1.620),
            5: (2.050, 0.845, 2.401), 10: (2.813, 0.331, 3.538)}
y_yes = np.where(cor == 1, np.sign(z), -np.sign(z))       # sign of the correct answer
for ep, (k, b, sd) in settings.items():
    zf = k * z + b + sd * rng.standard_normal(len(z))
    flip = np.sign(zf) != np.sign(z)
    cor_f = np.where(flip, 1 - cor, cor)
    conf_f = np.abs(zf)
    q = (conf_f >= LT).mean()
    d = decompose(u, 1 - cor, conf_f, 1 - cor_f, 1 - pc, q)
    m = int(np.floor(q * len(u) + 0.5))
    ct_in = (1 - cor)[top(u, m)].sum() / len(u)
    cwf = ((conf_f >= LT) & (cor_f == 0)).mean()
    print("   %2d     %.2f  %+.2f  %.2f  %.3f   %.4f  %.4f  %+.4f  %+.4f  %.4f  %+.4f  %.3f  %.3f  %.3f" % (
        ep, k, b, sd, q, cwf, ct_in, cwf - ct_in, d["d_ans"], d["S"], d["I"], d["mu"], flip.mean(),
        auroc(conf_f, cor_f)))

# ---------------------------------------------------------------- 3. information: the shift leans toward the right answer
print("\n3. Same epoch-2 setting, but fine-tuning moves log-odds toward the correct answer by delta (information).")
k, b, sd = settings[2]
for delta in (0.0, 0.3, 0.6):
    zf = k * z + b + sd * rng.standard_normal(len(z)) + delta * y_yes
    flip = np.sign(zf) != np.sign(z)
    cor_f = np.where(flip, 1 - cor, cor)
    conf_f = np.abs(zf)
    q = (conf_f >= LT).mean()
    d = decompose(u, 1 - cor, conf_f, 1 - cor_f, 1 - pc, q)
    print("   delta %.1f: r %+.4f = S %.4f - I %+.4f + D_ans %+.4f   (acc_f %.3f)" % (
        delta, d["r"], d["S"], d["I"], d["d_ans"], cor_f.mean()))

# ---------------------------------------------------------------- 4. finite sample: n = 2,574 binary items, 300 draws
print("\n4. Finite-sample spread at n = 2,574 (epoch-2 setting, pure garbling), 300 independent batteries:")
rows = []
for _ in range(300):
    z2, u2, pc2, cor2 = make_base(2574)
    zf = k * z2 + b + sd * rng.standard_normal(2574)
    flip = np.sign(zf) != np.sign(z2)
    cor_f = np.where(flip, 1 - cor2, cor2)
    conf_f = np.abs(zf)
    q = (conf_f >= LT).mean()
    d = decompose(u2, 1 - cor2, conf_f, 1 - cor_f, 1 - pc2, q)
    rows.append((d["r"], d["S"], d["I"], d["d_ans"], d["id_err"], d["alt_err"]))
a = np.array(rows)
for j, nm in enumerate(["r", "S", "I", "D_ans"]):
    print("   %-6s mean %+.4f  sd %.4f" % (nm, a[:, j].mean(), a[:, j].std()))
print("   max identity error %.1e (D_ans+D_rank), %.1e (core+IN_f-OUT_b)" % (a[:, 4].max(), a[:, 5].max()))


# ---------------------------------------------------------------- 5. section 2 at the K-implied base spread
# The committed fits give var(z_b) = R^2 * resid_sd^2 / ((1 - R^2) * k^2) on the binary items: SD 1.927 in every row of
# ladder/outputs/k/fit_epg_points.csv, as it must be for one base. The base above has SD 1.4, so its noise-to-signal ratio is
# about 1.38 times too large. Here the base log-odds are scaled to SD 1.93 with the same ranking and AUROC.
print("\n5. Section 2 again, base log-odds scaled to SD 1.93 (same ranking and AUROC; coverage at 0.8 rises).")
scale = 1.93 / 1.4
z5 = rng.normal(0.5, 1.4, len(u)) * scale
u5 = np.abs(z5)
cor5 = (rng.random(len(u5)) < expit(-0.4 + 1.2 * u5 / scale)).astype(int)
print("   base: acc %.3f  AUROC %.3f  coverage@0.8 %.3f  cw@0.8 %.4f" % (
    cor5.mean(), auroc(u5, cor5), (u5 >= LT).mean(), ((u5 >= LT) & (cor5 == 0)).mean()))
print("   epoch  r(CT)    AUROC drop  flips  cov_f")
for ep, (k, b, sd) in settings.items():
    zf = k * z5 + b + sd * rng.standard_normal(len(z5))
    flip = np.sign(zf) != np.sign(z5)
    cor_f = np.where(flip, 1 - cor5, cor5)
    conf_f = np.abs(zf)
    q = (conf_f >= LT).mean()
    m = int(np.floor(q * len(u5) + 0.5))
    ct_in = (1 - cor5)[top(u5, m)].sum() / len(u5)
    cwf = ((conf_f >= LT) & (cor_f == 0)).mean()
    print("   %2d    %+.4f   %.3f       %.3f  %.3f" % (ep, cwf - ct_in, auroc(u5, cor5) - auroc(conf_f, cor_f), flip.mean(), q))
