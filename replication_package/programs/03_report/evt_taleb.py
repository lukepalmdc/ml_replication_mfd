"""Stress-testing "Machine Forecast Disagreement" with tools from N. N. Taleb,
*Statistical Consequences of Fat Tails* (2020).

T1  kappa metric (Taleb, "How much data do you need? An operational, pre-asymptotic metric for fat-tailedness"):
      M(n) = E|S_n - E S_n|,  kappa(n0, n) = 2 - (log n - log n0) / log(M(n) / M(n0)).
      kappa = 0 for the Gaussian, 1 for the Cauchy. Under stable-type scaling M(n) ~ n^(1/(2-kappa)), the error
      of the mean shrinks like n^-(1-kappa)/(2-kappa), so N fat-tailed observations carry the information of
      N_g = N^(2(1-kappa)/(2-kappa)) Gaussian ones (our derivation from that scaling; a heuristic, not a theorem).
T2  meta-distribution of p-values (Taleb, "A short note on p-value hacking"): the reported p is one draw.
      We show its sampling distribution (stationary block bootstrap) and its path over rolling 10-year windows.
T3  "the sample mean is not the mean" / shadow mean (Cirillo & Taleb): replace the empirical crash tail
      with the fitted GPD tail; simulate the sampling distribution of the in-sample mean under the fitted model.
T4  graphical diagnostics: mean-excess function (rising line = power-law tail) and Zipf (log-log survival).
T5  ergodicity / ruin: time-average growth of the long-short trade under leverage vs the ensemble mean.
T6  STD vs MAD, Sharpe-ratio instability, and concentration of P&L in a few months.

Sign convention: H-L = High-MFD minus Low-MFD decile return (paper's Table 3). The *profitable* trade is
L-H = -(H-L). Its losses are the months when high-disagreement stocks surge.
Outputs: results/replication/evt/taleb_*.csv  and  results/replication/figures/taleb_*.{pdf,png}
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

ROOT = S.ROOT
OUT = ROOT / "results" / "replication" / "evt"
OUT.mkdir(parents=True, exist_ok=True)
S.apply()
rng = np.random.default_rng(987654321)
PAPER_END = "2022-11-30"
SOURCE = ("Method: N. N. Taleb, Statistical Consequences of Fat Tails (2020). Data: our replication of Bali, Kelly, "
          "Moerke & Rahman (RFS), 1976:08–2022:11 formation months.")

# ------------------------------------------------------------------ data
dec = pd.read_csv(ROOT / "data" / "derived" / "mfd_decile_returns.csv", parse_dates=["date"])
hl_all = dec[dec.port == "H-L"].pivot(index="date", columns="weighting", values="ret")
hl = hl_all[hl_all.index <= PAPER_END]
lh = -hl / 100            # profitable trade, decimal monthly returns
sys.path.insert(0, str(ROOT / "programs" / "02_analysis"))
from helper import get_factors  # noqa: E402
mkt = get_factors()["CAPM"]["Mkt-RF"]
mkt.index = mkt.index.to_timestamp("M") - pd.offsets.MonthEnd(1)
mkt = mkt.reindex(hl.index).dropna()
stock = pd.read_parquet(ROOT / "data" / "derived" / "mfd_deciles_stock_level.pq",
                        columns=["date", "port", "ret_exc_lead1m"])
stock = stock[stock.date <= PAPER_END].dropna()

SERIES = {"L−H EW": lh.ew.values, "L−H VW": lh.vw.values, "Market": mkt.values}
N = len(lh)


def nw(x, lags=6):
    r = sm.OLS(x, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return r.params[0], r.tvalues[0], r.pvalues[0]


def hill(x, frac=0.10):
    xs = np.sort(x[x > 0])[::-1]
    k = max(int(frac * len(xs)), 10)
    return 1 / (np.mean(np.log(xs[:k])) - np.log(xs[k]))


# =================================================================== T1  kappa
def M_of_n(sampler, n, B=20000):
    s = sampler((B, n)).sum(axis=1)
    return np.mean(np.abs(s - s.mean()))


def kappa_curve(sampler, ns, n0=1):
    m0 = M_of_n(sampler, n0)
    return np.array([2 - (np.log(n) - np.log(n0)) / np.log(M_of_n(sampler, n) / m0) for n in ns])


ns = np.array([2, 5, 10, 20, 30, 50, 100])
kap_rows, kap_curves = [], {}
for name, x in SERIES.items():
    xc = x - x.mean()
    # (a) bootstrap from the empirical distribution: a LOWER bound (the empirical law has all moments finite)
    emp = lambda size, xc=xc: rng.choice(xc, size=size, replace=True)
    # (b) Student-t with nu = two-tailed Hill alpha, scaled to the sample MAD (Taleb's usual calibration)
    nu = hill(np.abs(xc))
    t_s = lambda size, nu=nu: stats.t.rvs(nu, size=size, random_state=rng)
    k_emp = kappa_curve(emp, ns)
    k_t = kappa_curve(t_s, ns)
    kap_curves[name] = (k_emp, k_t)
    k30 = k_t[list(ns).index(30)]
    n_g = N ** (2 * (1 - k30) / (2 - k30))
    m, t, p = nw(x)
    kap_rows.append(dict(series=name, hill_alpha_abs=nu, kappa1_2_emp=k_emp[0], kappa1_30_emp=k_emp[4],
                         kappa1_2_t=k_t[0], kappa1_30_t=k_t[4], N=N, gaussian_equiv_N=n_g,
                         nw_t=t, t_deflated=t * np.sqrt(n_g / N)))
kap = pd.DataFrame(kap_rows).set_index("series")
kap.to_csv(OUT / "taleb_kappa.csv")
print("\n=== T1 kappa metric (Gaussian = 0, Cauchy = 1)")
print(kap.round(3).to_string())

# =================================================================== T2  meta-distribution of p-values
def stat_boot_idx(n, mean_block=6):
    idx = np.empty(n, dtype=int); idx[0] = rng.integers(n)
    new = rng.random(n) < 1 / mean_block; jumps = rng.integers(n, size=n)
    for i in range(1, n):
        idx[i] = jumps[i] if new[i] else (idx[i - 1] + 1) % n
    return idx


pmeta = {}
for w in ["ew", "vw"]:
    x = lh[w].values
    ps = np.array([nw(x[stat_boot_idx(N)])[2] for _ in range(3000)])
    pmeta[w] = ps
# same length after publication: what would a 36-month test say if the in-sample world continued?
roll = {}
for w in ["ew", "vw"]:
    s = lh[w]
    out = []
    for end in range(120, len(s) + 1, 3):
        win = s.iloc[end - 120:end].values
        out.append((s.index[end - 1], nw(win)[1], nw(win)[2]))
    roll[w] = pd.DataFrame(out, columns=["date", "t", "p"]).set_index("date")
prow = []
for w in ["ew", "vw"]:
    q = np.quantile(pmeta[w], [0.05, 0.25, 0.5, 0.75, 0.95])
    prow.append(dict(weighting=w, p_reported=nw(lh[w].values)[2], p_q05=q[0], p_q25=q[1], p_median=q[2],
                     p_q75=q[3], p_q95=q[4], share_p_above_005=(pmeta[w] > 0.05).mean(),
                     share_p_above_0001=(pmeta[w] > 0.001).mean(),
                     roll10y_share_insig=(roll[w].p > 0.05).mean(), roll10y_min_t=roll[w].t.min()))
pm = pd.DataFrame(prow).set_index("weighting")
pm.to_csv(OUT / "taleb_pvalue_metadistribution.csv")
print("\n=== T2 meta-distribution of p (block bootstrap, 3000 draws) and rolling 10-year windows")
print(pm.round(4).to_string())

# =================================================================== T3  shadow mean
def gpd_fit(loss, q=0.90):
    u = np.quantile(loss, q); exc = loss[loss > u] - u
    xi, _, beta = stats.genpareto.fit(exc, floc=0)
    return u, xi, beta, exc


shadow_rows, shadow_curves, sim_means = [], {}, {}
for name, w in [("L−H EW", "ew"), ("L−H VW", "vw")]:
    r = lh[w].values * 100; loss = -r
    u, xi, beta, exc = gpd_fit(loss)
    pu = (loss > u).mean()
    body = loss[loss <= u]
    def corrected_mean(xi_, beta_):
        tail_mean = u + beta_ / (1 - xi_)
        return -((1 - pu) * body.mean() + pu * tail_mean)
    # profile: for each xi, refit beta by ML holding xi fixed
    grid = np.linspace(0.0, 0.85, 35)
    prof = []
    for g in grid:
        b = stats.genpareto.fit(exc, f0=g, floc=0)[2]
        prof.append(corrected_mean(g, b))
    shadow_curves[name] = (grid, np.array(prof), xi)
    # bootstrap CI for xi
    xb = [stats.genpareto.fit(rng.choice(exc, len(exc)), floc=0)[0] for _ in range(400)]
    xi_hi = np.percentile(xb, 97.5)
    # simulate: sampling distribution of the 556-month sample mean if the fitted body+tail model is true
    sims = []
    for _ in range(20000):
        k = rng.binomial(N, pu)
        draws = np.concatenate([rng.choice(body, N - k), u + stats.genpareto.rvs(xi, scale=beta, size=k, random_state=rng)])
        sims.append(-draws.mean())
    sims = np.array(sims); true_mean = corrected_mean(xi, beta)
    sim_means[name] = (sims, true_mean, r.mean())
    zero_xi = grid[np.argmax(np.array(prof) <= 0)] if (np.array(prof) <= 0).any() else np.nan
    shadow_rows.append(dict(series=name, sample_mean=r.mean(), gpd_xi=xi, gpd_xi_hi=xi_hi,
                            shadow_mean_mle=true_mean,
                            shadow_mean_at_xi_hi=corrected_mean(xi_hi, stats.genpareto.fit(exc, f0=min(xi_hi, .95), floc=0)[2]),
                            xi_that_kills_premium=zero_xi,
                            P_sample_mean_overstates=(sims > true_mean).mean(),
                            median_overstatement=np.median(sims) - true_mean))
shadow = pd.DataFrame(shadow_rows).set_index("series")
shadow.to_csv(OUT / "taleb_shadow_mean.csv")
print("\n=== T3 shadow mean (% per month)")
print(shadow.round(3).to_string())

# =================================================================== T5  ergodicity / leverage
levs = np.round(np.arange(0.5, 6.01, 0.25), 2)
erg_rows = []
for name, w in [("L−H EW", "ew"), ("L−H VW", "vw")]:
    r = lh[w].values
    for L in levs:
        gross = 1 + L * r
        ruined = (gross <= 0).any()
        g = np.mean(np.log(np.clip(gross, 1e-12, None))) * 12 if not ruined else -np.inf
        wealth = np.cumprod(np.clip(gross, 0, None))
        mdd = 1 - np.min(wealth / np.maximum.accumulate(wealth))
        erg_rows.append(dict(series=name, leverage=L, ensemble_mean_ann=L * r.mean() * 12,
                             time_avg_growth_ann=g, ruined=ruined, max_drawdown=mdd))
erg = pd.DataFrame(erg_rows)
erg.to_csv(OUT / "taleb_ergodicity.csv", index=False)
for name in ["L−H EW", "L−H VW"]:
    e = erg[erg.series == name]
    kelly = e.loc[e.time_avg_growth_ann.idxmax()]
    ruin_L = 1 / (-lh["ew" if "EW" in name else "vw"].min())
    print(f"T5 {name}: growth-optimal leverage {kelly.leverage}x (growth {kelly.time_avg_growth_ann:.1%}/yr), "
          f"ruin above {ruin_L:.2f}x; at 3x: max drawdown {e.loc[e.leverage==3,'max_drawdown'].values[0]:.0%}")

# =================================================================== T6  STD vs MAD, Sharpe, concentration
sm_rows = []
for p in range(1, 11):
    x = stock.loc[stock.port == p, "ret_exc_lead1m"].values * 100
    # monthly cross-sections, as in Table 1
    g = stock.loc[stock.port == p].groupby("date").ret_exc_lead1m
    sd_t = g.std() * 100; mad_t = g.apply(lambda s: np.mean(np.abs(s - s.mean()))) * 100
    sm_rows.append(dict(decile=p, std=x.std(), mad=np.mean(np.abs(x - x.mean())),
                        std_over_mad=x.std() / np.mean(np.abs(x - x.mean())),
                        cv_monthly_std=sd_t.std() / sd_t.mean(), cv_monthly_mad=mad_t.std() / mad_t.mean()))
stdmad = pd.DataFrame(sm_rows).set_index("decile")
stdmad.to_csv(OUT / "taleb_std_vs_mad.csv")
print("\n=== T6 STD vs MAD by MFD decile (Gaussian STD/MAD = 1.2533)")
print(stdmad.round(3).to_string())

sharpe = {}
for name, x in SERIES.items():
    sr = x.mean() / x.std() * np.sqrt(12)
    bs = np.array([(lambda y: y.mean() / y.std())(x[stat_boot_idx(N)]) for _ in range(3000)]) * np.sqrt(12)
    # Lo (2002) iid-normal standard error for comparison
    se_normal = np.sqrt((1 + 0.5 * (sr / np.sqrt(12)) ** 2) / N) * np.sqrt(12)
    sharpe[name] = dict(sharpe_ann=sr, boot_lo=np.percentile(bs, 2.5), boot_hi=np.percentile(bs, 97.5),
                        normal_lo=sr - 1.96 * se_normal, normal_hi=sr + 1.96 * se_normal)
sharpe = pd.DataFrame(sharpe).T
sharpe.to_csv(OUT / "taleb_sharpe.csv")
print("\n=== Sharpe ratio, block-bootstrap vs Normal-theory 95% interval")
print(sharpe.round(3).to_string())

conc_rows = []
for name, w in [("L−H EW", "ew"), ("L−H VW", "vw")]:
    r = lh[w].values
    srt = np.sort(r)[::-1]
    tot = r.sum()
    for q in (0.01, 0.05, 0.10):
        k = int(np.ceil(q * N))
        conc_rows.append(dict(series=name, top_share=q, months=k, share_of_total_profit=srt[:k].sum() / tot,
                              worst_months_cost=np.sort(r)[:k].sum() / tot))
conc = pd.DataFrame(conc_rows)
conc.to_csv(OUT / "taleb_concentration.csv", index=False)
print("\n=== Concentration of the L-H P&L")
print(conc.round(3).to_string(index=False))

# post-publication power under kappa
post = -hl_all[hl_all.index > PAPER_END] / 100
for w, name in [("ew", "L−H EW"), ("vw", "L−H VW")]:
    x = lh[w].values
    k30 = kap.loc[name, "kappa1_30_t"]
    n_needed_g = (1.96 / (x.mean() / x.std())) ** 2               # Gaussian months to detect in-sample effect
    n_needed = n_needed_g ** ((2 - k30) / (2 * (1 - k30)))       # fat-tailed equivalent
    print(f"post-paper {name}: {len(post)} months observed; to detect the in-sample premium at 5% needs "
          f"~{n_needed_g:.0f} Gaussian months, ~{n_needed:.0f} months at kappa={k30:.2f}")


# =================================================================== figures
C = {"L−H EW": S.REP, "L−H VW": S.INK, "Market": "#9e9e9e"}

# F1 kappa
fig, axes = plt.subplots(1, 2, figsize=(S.FULL_W, 6.8 * S.CM), gridspec_kw={"width_ratios": [1.35, 1]})
ax = axes[0]
for name, (ke, kt) in kap_curves.items():
    ax.plot(ns, kt, "-o", color=C[name], ms=3.5, lw=1.5)
    ax.plot(ns, ke, ":", color=C[name], lw=1.1)
    dy = {"L−H EW": 0, "L−H VW": 0.012, "Market": -0.012}[name]
    ax.text(ns[-1] * 1.08, kt[-1] + dy, name, color=S.INK, fontsize=7.5, va="center")
ax.axhline(0, color="#bdbdbd", lw=0.9)
ax.text(2.1, 0.015, "Gaussian (κ = 0)", fontsize=7, color=S.INK_2, va="bottom")
ax.set_xscale("log"); ax.set_xlim(1.8, 260)
ax.set_xticks([2, 5, 10, 30, 100], ["2", "5", "10", "30", "100"])
ax.set_xlabel("n (months summed)"); ax.set_ylabel("κ(1, n)")
ax.set_title("Kappa: distance from Gaussian convergence")
ax = axes[1]
names = list(kap.index)
y = np.arange(len(names))[::-1]
ax.barh(y + 0.18, [N] * len(names), height=0.32, color="#e0e0e0", label="Months observed")
ax.barh(y - 0.18, kap.gaussian_equiv_N, height=0.32, color=[C[n] for n in names], label="Gaussian-equivalent")
for yi, n in zip(y, names):
    ax.text(kap.loc[n, "gaussian_equiv_N"] + 8, yi - 0.18, f"{kap.loc[n, 'gaussian_equiv_N']:.0f}",
            va="center", fontsize=7.5, color=S.INK)
ax.set_yticks(y, names); ax.grid(axis="x"); ax.grid(axis="y", visible=False)
ax.set_xlim(0, N * 1.2); ax.set_title("What 556 months are really worth")
ax.set_xlabel("Effective sample size")
ax.text(N + 8, y[0] + 0.18, f"{N} observed", va="center", fontsize=7.5, color=S.INK_2)
ax.text(kap.iloc[0].gaussian_equiv_N + 75, y[0] - 0.18, "Gaussian-equivalent", va="center", fontsize=7.5, color=S.INK_2)
S.header(fig, "The law of large numbers works slowly here",
         "Taleb’s κ metric; solid = Student-t calibrated to the Hill tail index, dotted = empirical bootstrap (a lower bound)")
S.footer(fig, "Notes: Gaussian-equivalent N = N^(2(1−κ)/(2−κ)) with κ = κ(1,30), from stable-type scaling of the mean absolute deviation of sums. " + SOURCE)
S.save(fig, "taleb_kappa")

# F2 p-value meta-distribution
fig, axes = plt.subplots(1, 2, figsize=(S.FULL_W, 6.8 * S.CM), gridspec_kw={"width_ratios": [1, 1.4], "wspace": 0.35})
ax = axes[0]
for w, name in [("ew", "L−H EW"), ("vw", "L−H VW")]:
    p = np.sort(pmeta[w]); e = np.arange(1, len(p) + 1) / len(p)
    ax.plot(p, e, color=C[name], lw=1.6)
    yy = 0.62 if w == "ew" else 0.30
    ax.text(np.quantile(p, yy) * 0.5, yy, name, color=S.INK, fontsize=7.5, va="center", ha="right")
ax.axvline(0.05, color=S.EXT, lw=1); ax.text(0.055, 0.05, "p = 0.05", color=S.EXT, fontsize=7.5)
ax.set_xscale("log"); ax.set_xlim(1e-9, 1)
ax.set_xlabel("p-value in a resampled history"); ax.set_ylabel("Cumulative share")
ax.set_title("Meta-distribution of the p-value")
ax = axes[1]
ax.axhspan(-1.96, 1.96, color="#f5f5f5", lw=0)
for w, name in [("ew", "L−H EW"), ("vw", "L−H VW")]:
    ax.plot(roll[w].index, roll[w].t, color=C[name], lw=1.5)
    ax.text(roll[w].index[-1] + pd.Timedelta(days=90), roll[w].t.iloc[-1], name, fontsize=7.5, va="center", color=S.INK)
ax.text(roll["ew"].index[0], 1.5, "not significant", fontsize=7, color=S.INK_2)
ax.set_ylabel("Newey-West t, trailing 10 years")
ax.xaxis.set_major_locator(mdates.YearLocator(5)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.set_xlim(roll["ew"].index[0], roll["ew"].index[-1] + pd.Timedelta(days=1500))
ax.set_title("The same test, decade by decade")
S.header(fig, "One p-value, many possible histories",
         "Left: p across 3,000 block-bootstrap resamples of the sample. Right: t-statistic in rolling 120-month windows (L−H, sign flipped)")
S.footer(fig, SOURCE)
S.save(fig, "taleb_pvalues")

# F3 shadow mean + simulated sample means
fig, axes = plt.subplots(1, 2, figsize=(S.FULL_W, 6.8 * S.CM))
ax = axes[0]
for name in shadow_curves:
    g, prof, xi = shadow_curves[name]
    ax.plot(g, prof, color=C[name], lw=1.6)
    ax.plot(xi, np.interp(xi, g, prof), "o", color=C[name], ms=5, mfc="white", mew=1.4)
    ax.text(g[-1] + 0.02, prof[-1], name, fontsize=7.5, va="center", color=S.INK)
ax.axhline(0, color="#9e9e9e", lw=0.9)
ax.set_xlim(0, 1.0)
ax.set_xlabel("Assumed crash-tail shape ξ (GPD)"); ax.set_ylabel("Tail-corrected premium (% / month)")
ax.set_title("Shadow mean vs tail assumption")
ax.text(0.02, 0.04, "circles: ML estimate of ξ", transform=ax.transAxes, fontsize=7, color=S.INK_2)
ax = axes[1]
for name in sim_means:
    sims, tm, smean = sim_means[name]
    lo, hi = np.percentile(sims, [0.5, 99.5])
    ax.hist(sims, bins=80, range=(lo, hi), density=True, histtype="step", color=C[name], lw=1.4)
    ax.axvline(tm, color=C[name], lw=1, ls=(0, (2, 2)))
    ax.text(hi, 0.3, name, color=S.INK, fontsize=7.5, ha="left")
ax.set_xlabel("Sample mean of a 556-month history (% / month)")
ax.set_ylabel("Density"); ax.set_title("Sampling distribution under the fitted tail")
ax.text(0.98, 0.95, "dashed = model’s true mean", transform=ax.transAxes, ha="right", va="top", fontsize=7, color=S.INK_2)
S.header(fig, "How much of the premium is a tail that has not shown up yet?",
         "Body = empirical months; crash tail above the 90th percentile of losses = generalized Pareto")
S.footer(fig, SOURCE)
S.save(fig, "taleb_shadow_mean")

# F4 mean excess + Zipf
fig, axes = plt.subplots(1, 2, figsize=(S.FULL_W, 6.6 * S.CM))
for name, x in SERIES.items():
    loss = -x * 100
    srt = np.sort(loss)
    us = srt[int(0.5 * len(srt)):-5]
    me = [np.mean(loss[loss > u] - u) for u in us]
    axes[0].plot(us, me, color=C[name], lw=1.5)
    axes[0].text(us[-1] + 0.4, me[-1], name, fontsize=7.5, va="center", color=S.INK)
    s = np.sort(loss)[::-1]; pos = s > 0
    surv = np.arange(1, len(s) + 1) / len(s)
    axes[1].plot(s[pos], surv[pos], "o", ms=2.6, color=C[name], mec="white", mew=0.2, label=name)
axes[1].legend(loc="lower left", markerscale=1.8)
axes[1].set_xlim(0.1, 60)
axes[0].set_xlabel("Threshold u (monthly loss, %)"); axes[0].set_ylabel("E[loss − u | loss > u]")
axes[0].set_title("Mean excess: rising = power law")
axes[1].set_xscale("log"); axes[1].set_yscale("log"); axes[1].grid(axis="both")
axes[1].set_xlabel("Monthly loss (%)"); axes[1].set_ylabel("P(loss > x)"); axes[1].set_title("Zipf plot")
S.header(fig, "Graphical EVT diagnostics of the trade’s loss tail",
         "Losses of the long-Low / short-High portfolio vs the market’s own losses")
S.footer(fig, SOURCE)
S.save(fig, "taleb_tail_diagnostics")

# F5 ergodicity
fig, ax = plt.subplots(figsize=(S.FULL_W, 6.6 * S.CM))
for name in ["L−H EW", "L−H VW"]:
    e = erg[erg.series == name]
    ok = np.isfinite(e.time_avg_growth_ann)
    ax.plot(e.leverage, e.ensemble_mean_ann * 100, color=C[name], lw=1.0, ls=(0, (2, 2)))
    ax.plot(e.leverage[ok], e.time_avg_growth_ann[ok] * 100, color=C[name], lw=1.8)
    ruinL = 1 / (-lh["ew" if "EW" in name else "vw"].min())
    ax.axvline(ruinL, color=C[name], lw=0.8, alpha=0.6)
    ax.text(ruinL + 0.05, ax.get_ylim()[1] if False else 5, f"{name}\nruin at {ruinL:.1f}×", fontsize=7.5,
            color=S.INK, va="bottom")
ax.axhline(0, color="#9e9e9e", lw=0.9)
ax.set_xlabel("Gross leverage on the long-short spread")
ax.set_ylabel("% per year")
ax.text(0.01, 0.97, "dashed = ensemble (arithmetic) mean × leverage\nsolid = time-average (compounded) growth",
        transform=ax.transAxes, va="top", fontsize=7.5, color=S.INK_2)
S.header(fig, "The ensemble mean is not what an investor earns",
         "Time-average growth of the MFD long-short trade vs the arithmetic premium the paper reports, by leverage")
S.footer(fig, "Notes: ruin = a single month with leverage × loss ≥ 100%. No financing or shorting costs, which would make this worse. " + SOURCE)
S.save(fig, "taleb_ergodicity")

# F6 STD vs MAD and concentration
fig, axes = plt.subplots(1, 2, figsize=(S.FULL_W, 6.6 * S.CM))
ax = axes[0]
ax.plot(stdmad.index, stdmad.std_over_mad, "-o", color=S.REP, ms=4.5, lw=1.5)
ax.axhline(np.sqrt(np.pi / 2), color="#9e9e9e", lw=0.9)
ax.text(1, np.sqrt(np.pi / 2) + 0.01, "Gaussian √(π/2) = 1.25", fontsize=7, color=S.INK_2, va="bottom")
ax.set_xticks(range(1, 11), ["Low"] + [str(i) for i in range(2, 10)] + ["High"])
ax.set_xlabel("MFD decile"); ax.set_ylabel("STD / MAD of stock returns")
ax.set_title("Table 1’s Sd overstates typical dispersion")
ax = axes[1]
for name, w in [("L−H EW", "ew"), ("L−H VW", "vw")]:
    r = np.sort(lh[w].values)[::-1]
    cum = np.cumsum(r) / r.sum()
    ax.plot(np.arange(1, N + 1) / N * 100, cum * 100, color=C[name], lw=1.6)
    k = int(0.05 * N)
    ax.annotate(f"{name}: best 5% of months\n= {cum[k-1]*100:.0f}% of total profit", (5, cum[k - 1] * 100),
                xytext=(38, 30 if w == "ew" else 60), textcoords="offset points", fontsize=7.2, color=S.INK,
                arrowprops=dict(arrowstyle="-", color="#9e9e9e", lw=0.7))
ax.axhline(100, color="#9e9e9e", lw=0.9)
ax.set_xlim(0, 112)
ax.set_xlabel("Best months, cumulative share of sample (%)")
ax.set_ylabel("Share of total profit (%)")
ax.set_title("Profit concentration")
S.header(fig, "Dispersion and concentration under fat tails",
         "Left: STD/MAD ratio by decile (Gaussian = 1.25). Right: cumulative share of total L−H profit from the best months")
S.footer(fig, SOURCE)
S.save(fig, "taleb_std_mad_concentration")
print("done")
