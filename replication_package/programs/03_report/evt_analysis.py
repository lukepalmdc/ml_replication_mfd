"""Extreme value theory (EVT) checks on "Machine Forecast Disagreement".

Question: do the paper's conclusions survive once we take fat tails seriously?

1. Tail index of stock returns, by MFD decile (Hill estimator).
   If the tail index alpha is below 4, the fourth moment is infinite: the sample standard deviation
   (Table 1 "Sd") has no finite sampling variance, and HAC/Newey-West variance estimates (Table 3
   t-stats) lose their usual guarantees. If alpha is below 2, even the variance is infinite.
2. Max-to-sum ratio test of moment existence, R_n(p) = max|X|^p / sum|X|^p, which tends to 0 iff E|X|^p < inf.
3. Tails of the long-short portfolio: Hill alpha, a peaks-over-threshold generalized Pareto (GPD)
   fit to the losses of the Low-minus-High strategy, and 99% VaR/ES next to the market factor.
4. Heavy-tail-robust inference on the H-L mean:
     Newey-West t (paper's method) | Ibragimov-Mueller group t-test (q = 4, 8, 12, 16) |
     stationary block bootstrap | sign test and Wilcoxon on the median | trimmed means |
     H-L built from within-decile *median* stock returns | H-L from 1%-winsorized stock returns |
     fragility: how many of the best months must be removed before the result loses significance.

Outputs: results/replication/evt/*.csv, *.tex  and  results/replication/figures/evt_*.{pdf,png}
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

ROOT = S.ROOT
OUT = ROOT / "results" / "replication" / "evt"
OUT.mkdir(parents=True, exist_ok=True)
S.apply()
rng = np.random.default_rng(987654321)

PAPER_END = "2022-11-30"
SOURCE = "Source: our replication of Bali, Kelly, Moerke & Rahman (RFS) with JKP/WRDS data, 1976:08–2022:11."


# =============================================================== estimators
def hill(x, k):
    """Hill tail-index estimate alpha from the k largest observations of positive data x."""
    xs = np.sort(x[x > 0])[::-1]
    k = np.asarray(k)
    logs = np.log(xs)
    csum = np.cumsum(logs)
    h = csum[k - 1] / k - logs[k]
    return 1.0 / h


def hill_ci(x, frac=0.02):
    xs = x[x > 0]
    k = max(int(frac * len(xs)), 10)
    a = hill(xs, k)
    return float(a), float(a / np.sqrt(k))  # asymptotic se = alpha / sqrt(k)


def max_to_sum(x, p):
    a = np.abs(x) ** p
    return np.maximum.accumulate(a) / np.cumsum(a)


def nw_t(x, lags=6):
    r = sm.OLS(x, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(r.params[0]), float(r.bse[0]), float(r.tvalues[0])


def ibragimov_mueller(x, q):
    """Group t-test: split the series into q consecutive blocks; t-test on the block means (q-1 df)."""
    blocks = np.array_split(np.asarray(x), q)
    m = np.array([b.mean() for b in blocks])
    t = m.mean() / (m.std(ddof=1) / np.sqrt(q))
    p = 2 * stats.t.sf(abs(t), q - 1)
    return float(m.mean()), float(t), float(p)


def stationary_bootstrap(x, B=5000, mean_block=6):
    x = np.asarray(x); n = len(x)
    p = 1 / mean_block
    means = np.empty(B)
    for b in range(B):
        idx = np.empty(n, dtype=int)
        idx[0] = rng.integers(n)
        new = rng.random(n) < p
        jumps = rng.integers(n, size=n)
        for i in range(1, n):
            idx[i] = jumps[i] if new[i] else (idx[i - 1] + 1) % n
        means[b] = x[idx].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    pval = 2 * min((means >= 0).mean(), (means <= 0).mean())
    return float(lo), float(hi), float(pval)


def gpd_fit(losses, q=0.90, B=500):
    u = np.quantile(losses, q)
    exc = losses[losses > u] - u
    xi, _, beta = stats.genpareto.fit(exc, floc=0)
    boots = []
    for _ in range(B):
        s = rng.choice(exc, len(exc), replace=True)
        boots.append(stats.genpareto.fit(s, floc=0)[0])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(u=u, n_exc=len(exc), xi=xi, beta=beta, xi_lo=lo, xi_hi=hi)


def var_es(losses, gp, level=0.99):
    n, nu = len(losses), gp["n_exc"]
    xi, beta, u = gp["xi"], gp["beta"], gp["u"]
    var = u + beta / xi * (((n / nu) * (1 - level)) ** (-xi) - 1)
    es = (var + beta - xi * u) / (1 - xi) if xi < 1 else np.inf
    return var, es


# =============================================================== data
stock = pd.read_parquet(ROOT / "data" / "derived" / "mfd_deciles_stock_level.pq")
stock = stock[stock.date <= PAPER_END]
dec = pd.read_csv(ROOT / "data" / "derived" / "mfd_decile_returns.csv", parse_dates=["date"])
hl_all = dec[dec.port == "H-L"].pivot(index="date", columns="weighting", values="ret")
hl = hl_all[hl_all.index <= PAPER_END]

sys.path.insert(0, str(ROOT / "programs" / "02_analysis"))
from helper import get_factors  # noqa: E402
mkt = get_factors()["CAPM"]["Mkt-RF"] * 100
mkt.index = mkt.index.to_timestamp("M") - pd.offsets.MonthEnd(1)  # align: holding month t+1 -> formation t
mkt = mkt.reindex(hl.index).dropna()


# =============================================================== 1. stock-level tails by decile
rows = []
for p in range(1, 11):
    r = stock.loc[stock.port == p, "ret_exc_lead1m"].dropna().values
    lr = np.log1p(np.clip(r, -0.9999, None))
    a_r, se_r = hill_ci(r)            # right tail of simple returns (lottery-like upside)
    a_l, se_l = hill_ci(-lr)          # left tail of log returns (simple returns are bounded at -100%)
    iqr = np.subtract(*np.percentile(r, [75, 25])) * 100
    rows.append(dict(decile=p, n=len(r), mean=r.mean() * 100, median=np.median(r) * 100,
                     sd=r.std() * 100, iqr=iqr, sd_over_iqr=r.std() * 100 / iqr,
                     skew=stats.skew(r), alpha_right=a_r, se_right=se_r, alpha_left=a_l, se_left=se_l))
tails = pd.DataFrame(rows).set_index("decile")
tails.to_csv(OUT / "stock_tails_by_decile.csv")
print("\n=== Stock-level tails by MFD decile (paper sample; Hill alpha at top 2%)")
print(tails.round(2).to_string())

# pooled moment-existence diagnostics
pooled = stock.ret_exc_lead1m.dropna().sample(frac=1, random_state=1).values
ms = {p: max_to_sum(pooled, p)[-1] for p in (1, 2, 3, 4)}
print("max-to-sum at n=%d:" % len(pooled), {k: round(v, 4) for k, v in ms.items()})


# =============================================================== 2. portfolio tails
prow = []
for name, x in [("H-L EW", hl.ew.values), ("H-L VW", hl.vw.values), ("Market", mkt.values)]:
    loss = (x if name.startswith("H-L") else -x)  # loss of the profitable side: L-H loses when H-L > 0
    gp = gpd_fit(loss)
    v, e = var_es(loss, gp)
    a_up, se_up = hill_ci(x, 0.10)
    a_dn, se_dn = hill_ci(-x, 0.10)
    prow.append(dict(series=name, mean=x.mean(), sd=x.std(), skew=stats.skew(x),
                     ex_kurt=stats.kurtosis(x), jb_p=stats.jarque_bera(x).pvalue,
                     hill_upper=a_up, hill_upper_se=se_up, hill_lower=a_dn, hill_lower_se=se_dn,
                     gpd_xi=gp["xi"], gpd_xi_lo=gp["xi_lo"], gpd_xi_hi=gp["xi_hi"], gpd_n=gp["n_exc"],
                     VaR99=v, ES99=e, worst=loss.max(),
                     ms4=max_to_sum(x, 4)[-1], ms2=max_to_sum(x, 2)[-1]))
port_tails = pd.DataFrame(prow).set_index("series")
port_tails.to_csv(OUT / "portfolio_tails.csv")
print("\n=== Portfolio tails (monthly %, paper sample). 'loss' = loss of long-Low/short-High; market = long")
print(port_tails.round(3).T.to_string())


# =============================================================== 3. robust inference on the H-L mean
def robust_table(hlx, w):
    x = hlx[w].values
    out = []
    m, se, t = nw_t(x)
    out.append(("Newey-West t (paper)", m, t, 2 * stats.norm.sf(abs(t)), m - 1.96 * se, m + 1.96 * se))
    for q in (4, 8, 12, 16):
        mm, tt, pp = ibragimov_mueller(x, q)
        half = stats.t.ppf(0.975, q - 1) * abs(mm / tt)
        out.append((f"Ibragimov-Mueller q={q}", mm, tt, pp, mm - half, mm + half))
    lo, hi, pb = stationary_bootstrap(x)
    out.append(("Stationary bootstrap", x.mean(), np.nan, pb, lo, hi))
    med = np.median(x)
    sign_p = stats.binomtest(int((x < 0).sum()), len(x), 0.5).pvalue
    out.append(("Median (sign test)", med, np.nan, sign_p, np.nan, np.nan))
    out.append(("Wilcoxon signed-rank", med, np.nan, stats.wilcoxon(x).pvalue, np.nan, np.nan))
    for trim in (0.05, 0.10):
        tm = stats.trim_mean(x, trim)
        xs = np.sort(x); g = int(trim * len(x)); xw = np.clip(x, xs[g], xs[-g - 1])
        se_w = np.sqrt(sm.stats.sandwich_covariance.cov_hac(sm.OLS(xw, np.ones(len(xw))).fit(), nlags=6)[0, 0]) / (1 - 2 * trim)
        out.append((f"{int(trim*100)}% trimmed mean", tm, tm / se_w, 2 * stats.norm.sf(abs(tm / se_w)),
                    tm - 1.96 * se_w, tm + 1.96 * se_w))
    return pd.DataFrame(out, columns=["method", "estimate", "t", "p", "ci_lo", "ci_hi"]).assign(weighting=w)


# H-L from cross-sectional medians and from winsorized stock returns (EW only makes sense here)
def stock_level_variants(st):
    st = st.dropna(subset=["ret_exc_lead1m"])
    med = st.groupby(["date", "port"]).ret_exc_lead1m.median().unstack() * 100
    win = st.copy()
    win["r"] = win.groupby("date").ret_exc_lead1m.transform(
        lambda s: s.clip(s.quantile(0.01), s.quantile(0.99)))
    wm = win.groupby(["date", "port"]).r.mean().unstack() * 100
    return pd.DataFrame({"median": med[10] - med[1], "winsor1": wm[10] - wm[1]})


variants = stock_level_variants(stock)
rob = pd.concat([robust_table(hl, "ew"), robust_table(hl, "vw")])
for col, label in [("median", "H-L of decile medians"), ("winsor1", "H-L, stock returns winsorized 1%")]:
    m, se, t = nw_t(variants[col].values)
    rob = pd.concat([rob, pd.DataFrame([dict(method=label, estimate=m, t=t, p=2 * stats.norm.sf(abs(t)),
                                             ci_lo=m - 1.96 * se, ci_hi=m + 1.96 * se, weighting="ew")])])
rob.to_csv(OUT / "robust_inference.csv", index=False)
print("\n=== Robust inference on the High-minus-Low mean (paper sample)")
print(rob.round(3).to_string(index=False))


# fragility: remove the k most negative H-L months (the best months for the Low-High trade)
def fragility(x, kmax=60):
    xs = np.sort(x)  # most negative first
    res = []
    for k in range(kmax + 1):
        _, _, t = nw_t(xs[k:]) if k else nw_t(x)
        res.append((k, xs[k:].mean(), t))
    return pd.DataFrame(res, columns=["k_removed", "mean", "t_nw_unordered"])


# Removing months destroys the time order, so use plain iid t on the trimmed set, plus IM on the original
# order with those months deleted (keeps time structure).
frag = {}
for w in ["ew", "vw"]:
    x = hl[w]
    order = x.sort_values().index
    rows_ = []
    for k in range(0, 61):
        keep = x.drop(order[:k])
        _, _, t = nw_t(keep.values)
        _, t_im, _ = ibragimov_mueller(keep.values, 8)
        rows_.append((k, keep.mean(), t, t_im))
    frag[w] = pd.DataFrame(rows_, columns=["k", "mean", "t_nw", "t_im8"])
    k_star = frag[w].loc[frag[w].t_nw.abs() < 1.96, "k"].min()
    print(f"fragility {w}: NW |t| falls below 1.96 after removing k = {k_star} best months "
          f"({k_star / len(x) * 100:.1f}% of {len(x)} months)")
    frag[w].to_csv(OUT / f"fragility_{w}.csv", index=False)

# full-sample post-paper robust check
post = hl_all[hl_all.index > PAPER_END]
for w in ["ew", "vw"]:
    m, _, t = nw_t(post[w].values)
    print(f"post-paper {w}: mean {m:.2f}, NW t {t:.2f}, IM q=4 t {ibragimov_mueller(post[w].values, 4)[1]:.2f}")


# =============================================================== figures
# --- Fig A: tail index by decile
fig, axes = plt.subplots(1, 2, figsize=(S.FULL_W, 6.8 * S.CM), sharey=True)
x = tails.index.values
for ax, col, se, title in [(axes[0], "alpha_left", "se_left", "Left tail (losses, log returns)"),
                           (axes[1], "alpha_right", "se_right", "Right tail (gains, simple returns)")]:
    ax.axhspan(0, 2, color="#fdecea", lw=0, zorder=0)
    ax.axhspan(2, 4, color="#fff4e5", lw=0, zorder=0)
    ax.errorbar(x, tails[col], yerr=1.96 * tails[se], fmt="o-", color=S.REP, ms=5, lw=1.4,
                elinewidth=1.1, capsize=0, zorder=3)
    ax.text(10.4, 1.0, "infinite\nvariance", fontsize=7, color=S.INK_2, va="center")
    ax.text(10.4, 3.0, "infinite\nkurtosis", fontsize=7, color=S.INK_2, va="center")
    ax.set_xticks(x, ["Low"] + [str(i) for i in range(2, 10)] + ["High"])
    ax.set_xlim(0.5, 11.6)
    ax.set_title(title)
    ax.set_xlabel("MFD decile")
axes[0].set_ylim(0, max(6, tails[["alpha_left", "alpha_right"]].values.max() + 1))
axes[0].set_ylabel("Hill tail index α (top 2%)")
S.header(fig, "High-disagreement stocks live in the fat-tail zone",
         "Hill estimates of the tail index of monthly stock returns by MFD decile, with 95% intervals; lower α = fatter tail")
S.footer(fig, "Notes: α < 4 means the fourth moment does not exist, so the sampling error of a standard deviation is unbounded; "
              "α < 2 means the variance itself is infinite. " + SOURCE)
S.save(fig, "evt_tail_index_by_decile")

# --- Fig B: max-to-sum ratio, pooled stock returns
fig, axes = plt.subplots(1, 2, figsize=(S.FULL_W, 6.4 * S.CM))
n = np.arange(1, len(pooled) + 1)
grid = np.unique(np.logspace(1, np.log10(len(pooled)), 400).astype(int)) - 1
for p, c in [(2, S.REP), (4, S.EXT)]:
    r = max_to_sum(pooled, p)
    axes[0].plot(n[grid], r[grid], color=c, lw=1.5)
    axes[0].text(n[grid][-1] * 1.15, r[grid][-1], f"p = {p}", color=S.INK, fontsize=7.5, va="center")
axes[0].set_xscale("log")
axes[0].set_xlim(10, len(pooled) * 4)
axes[0].set_title("Stock returns, pooled")
axes[0].set_xlabel("Observations n (log scale)")
axes[0].set_ylabel("max |X|ᵖ / Σ |X|ᵖ")
for w, c, lab in [("ew", S.REP, "EW"), ("vw", S.INK, "VW")]:
    r = max_to_sum(hl[w].values, 4)
    axes[1].plot(np.arange(1, len(r) + 1), r, color=c, lw=1.4)
    axes[1].text(len(r) + 8, r[-1], f"H−L {lab}", color=S.INK, fontsize=7.5, va="center")
rm = max_to_sum(mkt.values, 4)
axes[1].plot(np.arange(1, len(rm) + 1), rm, color="#9e9e9e", lw=1.2)
axes[1].text(len(rm) + 8, rm[-1], "Market", color=S.INK_2, fontsize=7.5, va="center")
axes[1].set_xlim(0, len(rm) * 1.18)
axes[1].set_title("Monthly portfolio returns, p = 4")
axes[1].set_xlabel("Months n")
S.header(fig, "Moment-existence check: does the 4th moment settle down?",
         "Max-to-sum ratio tends to zero only if E|X|ᵖ is finite; a ratio that stays high or jumps signals an infinite moment")
S.footer(fig, SOURCE)
S.save(fig, "evt_max_to_sum")

# --- Fig C: tail of the long-short losses (log-log survival) vs Normal and GPD
fig, axes = plt.subplots(1, 2, figsize=(S.FULL_W, 6.8 * S.CM), sharey=True)
for ax, (name, w) in zip(axes, [("Equal-weighted", "ew"), ("Value-weighted", "vw")]):
    loss = hl[w].values  # loss of long Low / short High
    xs = np.sort(loss)[::-1]
    surv = np.arange(1, len(xs) + 1) / (len(xs) + 1)
    pos = xs > 0
    ax.plot(xs[pos], surv[pos], "o", ms=3.2, color=S.REP, mec="white", mew=0.3, zorder=3, label="Empirical")
    grid_x = np.linspace(xs[pos].min(), xs.max() * 1.4, 200)
    ax.plot(grid_x, stats.norm.sf(grid_x, loss.mean(), loss.std()), color="#9e9e9e", lw=1.3, label="Normal, same mean & sd")
    gp = gpd_fit(loss, B=1)
    pu = (loss > gp["u"]).mean()
    gx = grid_x[grid_x > gp["u"]]
    ax.plot(gx, pu * stats.genpareto.sf(gx - gp["u"], gp["xi"], scale=gp["beta"]), color=S.EXT, lw=1.6,
            label=f"GPD tail fit, ξ = {gp['xi']:.2f}")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_ylim(1e-4, 1)
    ax.set_xlim(0.5, 80)
    ax.grid(axis="both", which="major")
    ax.set_title(name)
    ax.set_xlabel("Monthly loss of the Low − High trade (%)")
    ax.legend(loc="lower left")
axes[0].set_ylabel("P(loss > x)")
S.header(fig, "The trade’s crash months are far more extreme than a Normal predicts",
         "Log-log survival function of monthly losses of the long-Low / short-High MFD portfolio, with a peaks-over-threshold fit")
S.footer(fig, "Notes: GPD fitted to losses above the 90th percentile. ξ > 0 indicates a power-law (Fréchet-type) tail with index 1/ξ. " + SOURCE)
S.save(fig, "evt_crash_tail")

# --- Fig D: robust inference forest
fig, axes = plt.subplots(1, 2, figsize=(S.FULL_W, 8.2 * S.CM), sharex=True, sharey=True)
methods = list(dict.fromkeys(rob.method))
ypos = {m: i for i, m in enumerate(methods[::-1])}
for ax, w, title in zip(axes, ["ew", "vw"], ["Equal-weighted H−L", "Value-weighted H−L"]):
    d = rob[rob.weighting == w].reset_index(drop=True)
    for m in methods:
        if m not in set(d.method):
            ax.text(-1.0, ypos[m], "equal-weighted only", fontsize=7, color=S.INK_2, ha="center", va="center")
    for _, r in d.iterrows():
        yi = ypos[r.method]
        sig = r.p < 0.05
        col = S.REP if sig else S.EXT
        if np.isfinite(r.ci_lo):
            ax.hlines(yi, r.ci_lo, r.ci_hi, color=col, lw=1.4)
        ax.plot(r.estimate, yi, "o", ms=5, color=col, mfc=col if sig else "white", mew=1.3)
        ax.text(1.02, yi, f"p {r.p:.3f}" if r.p >= 0.001 else "p<.001", transform=ax.get_yaxis_transform(),
                fontsize=7, va="center", color=S.INK, family="Cascadia Mono")
    ax.axvline(0, color="#9e9e9e", lw=0.9)
    ax.set_yticks(list(ypos.values()), list(ypos.keys()))
    ax.tick_params(axis="y", labelleft=(w == "ew"))
    ax.grid(axis="x"); ax.grid(axis="y", visible=False)
    ax.set_title(title)
    ax.set_xlabel("% per month")
S.header(fig, "Heavy-tail-robust tests: the spread’s sign is not an artefact of a few months",
         "Estimates of the High − Low MFD spread with 95% intervals; filled = significant at 5%, hollow orange = not")
S.footer(fig, "Notes: Ibragimov-Müller splits the sample into q blocks and t-tests the block means, valid under heavy tails and "
              "serial dependence. Bootstrap: stationary, mean block 6 months, 5,000 draws. " + SOURCE)
fig.subplots_adjust(wspace=0.35)
S.save(fig, "evt_robust_inference")

# --- Fig E: fragility
fig, ax = plt.subplots(figsize=(S.FULL_W, 6.4 * S.CM))
ax.axhspan(-1.96, 1.96, color="#f5f5f5", lw=0, zorder=0)
for w, c, lab in [("ew", S.REP, "Equal-weighted"), ("vw", S.INK, "Value-weighted")]:
    f = frag[w]
    ax.plot(f.k, f.t_nw, color=c, lw=1.6)
    ax.plot(f.k, f.t_im8, color=c, lw=1.0, ls=(0, (1, 1.5)))
    ks = f.loc[f.t_nw.abs() < 1.96, "k"]
    if len(ks):
        k0 = ks.min()
        ax.plot(k0, f.loc[f.k == k0, "t_nw"].values[0], "o", ms=6, color=c, mfc="white", mew=1.4, zorder=4)
    ax.text(f.k.iloc[-1] + 1, f.t_nw.iloc[-1], lab, fontsize=7.5, va="center", color=S.INK)
kk = {w: int(frag[w].loc[frag[w].t_nw.abs() < 1.96, "k"].min()) for w in ["ew", "vw"]}
ax.text(0.97, 0.06,
        "Newey-West |t| drops below 1.96 after removing\n"
        f"  equal-weighted   {kk['ew']:>2} best months  ({kk['ew']/len(hl)*100:.1f}% of sample)\n"
        f"  value-weighted   {kk['vw']:>2} best months  ({kk['vw']/len(hl)*100:.1f}% of sample)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5, family="Cascadia Mono",
        color=S.INK, linespacing=1.5)
ax.text(0.5, 0.0, "|t| < 1.96", fontsize=7.5, color=S.INK_2, va="center")
ax.set_xlim(0, 72)
ax.set_xlabel("Number of best months (most negative H−L) removed")
ax.set_ylabel("t-statistic of the H−L mean")
S.header(fig, "How many months does the result rest on?",
         "t-statistic after deleting the k most favourable months; solid = Newey-West, dotted = Ibragimov-Müller (q = 8)")
S.footer(fig, SOURCE)
S.save(fig, "evt_fragility")

# --- LaTeX summary table
lt = port_tails[["mean", "sd", "skew", "ex_kurt", "hill_lower", "hill_upper", "gpd_xi", "VaR99", "ES99", "worst"]].copy()
lt.columns = ["Mean", "Sd", "Skew", "Ex.kurt", r"$\alpha$ lower", r"$\alpha$ upper", r"GPD $\xi$", "VaR99", "ES99", "Worst"]
tex = [r"\begin{tabular}{@{}l" + "c" * lt.shape[1] + "@{}}", r"\toprule",
       "&" + "&".join(lt.columns) + r"\\", r"\midrule"]
tex += [name + "&" + "&".join(f"{v:.2f}" for v in row) + r"\\" for name, row in lt.iterrows()]
tex += [r"\bottomrule", r"\end{tabular}"]
(OUT / "portfolio_tails.tex").write_text("\n".join(tex).replace("-", "{-}").replace("H{-}L", "H$-$L"))
print("done")
