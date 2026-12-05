"""Stress tests of the MFD anomaly beyond the paper's own robustness checks.

W1  Is MFD repackaged idiosyncratic volatility / lottery demand?  (correlations, IVOL x MFD double sorts, Fama-MacBeth)
W2  Microcaps: drop JKP size groups 'micro' and 'nano' (below the NYSE 20th percentile) and re-sort.
W3  Long leg vs short leg: Low - market and market - High.
W4  Mechanical MFD: does MFD orthogonal to |mean forecast| and characteristic extremity still price?
W5  Trading costs: decile turnover x half the Corwin-Schultz high-low spread.
W6  Table 1 under fat tails: Hill tail indices of the Table 1 variables; STD vs MAD/IQR risk gradient;
    variance share of the top 1% of observations; sampling efficiency of STD vs MAD.

Sample: formation months 1976:08-2022:11 (paper sample). Outputs: results/replication/weakness/*.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "replication" / "weakness"
OUT.mkdir(parents=True, exist_ok=True)
DER = ROOT / "data" / "derived"
END = pd.Timestamp("2022-11-30")
rng = np.random.default_rng(987654321)


def nw(x, lags=6):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    r = sm.OLS(x, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return r.params[0], r.tvalues[0]


def to_month_end(d):
    return pd.to_datetime(d.astype(str), format="%Y%m%d") + pd.offsets.MonthEnd(0)


# ------------------------------------------------------------------ data
CHARS = ["ivol_capm_21d", "rmax1_21d", "turnover_126d", "bidaskhl_21d", "market_equity", "ami_126d",
         "zero_trades_21d"]
base = pd.read_parquet(ROOT / "data" / "mfd" / "main_data.pq")
base = base[(base.date <= END)].dropna(subset=["mfd", "ret_exc_lead1m"])
ch = pd.read_parquet(DER / "JKP_chars.pq", columns=CHARS).reset_index()
ch["date"] = to_month_end(ch.date)
ch = ch[(ch.date >= base.date.min()) & (ch.date <= END)]
df = base.merge(ch, on=["date", "permno"], how="left")
dec = pd.read_parquet(DER / "mfd_deciles_stock_level.pq", columns=["date", "permno", "port"])
df = df.merge(dec, on=["date", "permno"], how="left")
df["ret"] = df.ret_exc_lead1m * 100

# characteristic extremity: mean |rank-normalised char| (MFD's trees disagree most at the edges)
sg_path = DER / "char_extremity.pq"
if not sg_path.exists():
    pf = pq.ParquetFile(DER / "JKP_ranknorm.pq")
    parts = []
    for b in pf.iter_batches(batch_size=200_000):
        t = b.to_pandas()
        if "date" not in t.columns:
            t = t.reset_index()
        num = t.drop(columns=[c for c in ["date", "permno"] if c in t]).astype("float32")
        parts.append(pd.DataFrame({"date": t["date"].values, "permno": t["permno"].values,
                                   "extremity": num.abs().mean(axis=1).values}))
    pd.concat(parts).to_parquet(sg_path)
ext = pd.read_parquet(sg_path)
ext["date"] = to_month_end(ext.date)
df = df.merge(ext, on=["date", "permno"], how="left")

# JKP size group from the raw file (cached)
sz_path = DER / "size_grp.pq"
if not sz_path.exists():
    parts = []
    for c in pd.read_csv(ROOT / "data" / "raw" / "usa.csv", usecols=["permno", "date", "size_grp"],
                         chunksize=2_000_000, dtype={"size_grp": "category"}):
        parts.append(c[c.date >= 19760731])
    pd.concat(parts).to_parquet(sz_path)
sz = pd.read_parquet(sz_path)
sz["date"] = to_month_end(sz.date)
sz = sz.drop_duplicates(["date", "permno"])
df = df.merge(sz, on=["date", "permno"], how="left")
print("rows", len(df), "size_grp coverage", df.size_grp.notna().mean().round(3))


def sort_ret(d, var, n, w="ew", by=None):
    """Monthly n-tile sort on var (optionally within groups `by`); returns date x [group] x port returns."""
    keys = ["date"] + ([by] if by else [])
    d = d.dropna(subset=[var]).copy()
    d["q"] = d.groupby(keys)[var].transform(lambda s: pd.qcut(s.rank(method="first"), n, labels=False) + 1)
    if w == "ew":
        r = d.groupby(keys + ["q"]).ret.mean()
    else:
        r = d.groupby(keys + ["q"]).apply(lambda g: np.average(g.ret, weights=g.me))
    return r.unstack("q")


def spread_row(r, label, extra=None):
    s = (r[1] - r[r.columns.max()])
    row = dict(test=label, mean=s.mean(), t=nw(s.values)[1],
               mean_2003=s[s.index >= "2003-01-01"].mean(), t_2003=nw(s[s.index >= "2003-01-01"].values)[1])
    row.update(extra or {})
    return row, s


rows = []

# =================================================================== W1  IVOL / MAX
cs = df.groupby("date")[["mfd", "ivol_capm_21d", "rmax1_21d", "turnover_126d", "bidaskhl_21d", "market_equity",
                         "extremity"]].corr(method="spearman")
corr = cs.xs("mfd", level=1).mean().drop("mfd")
corr.to_csv(OUT / "w1_mfd_rank_correlations.csv")
print("\n=== W1 avg monthly Spearman corr with MFD\n", corr.round(3).to_string())

dsort = {}
for w in ["ew", "vw"]:
    base_r = sort_ret(df, "mfd", 10, w)
    r0, s0 = spread_row(base_r, f"MFD deciles, {w.upper()} (baseline)")
    rows.append(r0)
    for ctrl, nm in [("ivol_capm_21d", "IVOL"), ("rmax1_21d", "MAX")]:
        d = df.dropna(subset=[ctrl]).copy()
        d["ctrl_q"] = d.groupby("date")[ctrl].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False) + 1)
        within = sort_ret(d, "mfd", 5, w, by="ctrl_q")                     # date, ctrl_q x MFD quintile
        sp = (within[1] - within[5]).unstack("ctrl_q")                      # date x ctrl_q
        avg = sp.mean(axis=1)
        r, _ = spread_row(pd.DataFrame({1: avg, 5: 0 * avg}), f"MFD Q1-Q5 within {nm} quintiles, {w.upper()}")
        rows.append(r)
        dsort[(w, nm)] = sp
        # reverse: control spread within MFD quintiles
        d["mfd_q"] = d.groupby("date").mfd.transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False) + 1)
        within2 = sort_ret(d, ctrl, 5, w, by="mfd_q")
        avg2 = (within2[1] - within2[5]).unstack("mfd_q").mean(axis=1)
        r, _ = spread_row(pd.DataFrame({1: avg2, 5: 0 * avg2}), f"{nm} Q1-Q5 within MFD quintiles, {w.upper()}")
        rows.append(r)
    print(w, "done W1 sorts")

# Fama-MacBeth with cross-sectionally rank-standardised regressors
def rnorm(s):
    r = s.rank(pct=True)
    return (r - r.mean()) / r.std()


REG = {"mfd": "MFD", "ivol_capm_21d": "IVOL", "rmax1_21d": "MAX", "turnover_126d": "TURN",
       "market_equity": "SIZE", "bidaskhl_21d": "SPREAD", "extremity": "EXTREMITY", "absfc": "|mean forecast|"}
df["absfc"] = df.mfd_mean.abs()
specs = {"(1) MFD": ["mfd"], "(2) +IVOL": ["mfd", "ivol_capm_21d"],
         "(3) +IVOL+MAX+TURN+SIZE+SPREAD": ["mfd", "ivol_capm_21d", "rmax1_21d", "turnover_126d", "market_equity", "bidaskhl_21d"],
         "(4) +|forecast|+EXTREMITY": ["mfd", "absfc", "extremity"],
         "(5) all": ["mfd", "ivol_capm_21d", "rmax1_21d", "turnover_126d", "market_equity", "bidaskhl_21d", "absfc", "extremity"]}
fmb_rows = []
for name, xs in specs.items():
    d = df.dropna(subset=xs + ["ret"]).copy()
    for x in xs:
        d[x] = d.groupby("date")[x].transform(rnorm)
    coefs = d.groupby("date").apply(lambda g: pd.Series(np.linalg.lstsq(
        np.column_stack([np.ones(len(g))] + [g[x].values for x in xs]), g.ret.values, rcond=None)[0][1:], index=xs))
    for x in xs:
        m, t = nw(coefs[x].values)
        m3, t3 = nw(coefs.loc[coefs.index >= "2003-01-01", x].values)
        fmb_rows.append(dict(spec=name, var=REG[x], coef=m, t=t, coef_2003=m3, t_2003=t3))
fmb = pd.DataFrame(fmb_rows)
fmb.to_csv(OUT / "w1_fama_macbeth.csv", index=False)
print("\n=== W1/W4 Fama-MacBeth (% per month per 1-sd rank move)\n", fmb.round(3).to_string(index=False))

# =================================================================== W2  microcaps
nm_df = df[~df.size_grp.isin(["micro", "nano"]) & df.size_grp.notna()]
print("\nshare of stock-months that are micro/nano:", df.size_grp.isin(["micro", "nano"]).mean().round(3))
micro_share = df[df.port == 10].size_grp.isin(["micro", "nano"]).mean(), df[df.port == 1].size_grp.isin(["micro", "nano"]).mean()
print("micro/nano share in High decile %.2f, Low decile %.2f" % (micro_share[0], micro_share[1]))
for w in ["ew", "vw"]:
    r, _ = spread_row(sort_ret(nm_df, "mfd", 10, w), f"MFD deciles ex-microcaps, {w.upper()}")
    rows.append(r)

# =================================================================== W3  long vs short legs
legs = []
for w in ["ew", "vw"]:
    r = sort_ret(df, "mfd", 10, w)
    mkt = df.groupby("date").ret.mean() if w == "ew" else df.groupby("date").apply(lambda g: np.average(g.ret, weights=g.me))
    for nm, s in [("long leg (Low - all stocks)", r[1] - mkt), ("short leg (all stocks - High)", mkt - r[10])]:
        m, t = nw(s.values); m3, t3 = nw(s[s.index >= "2003-01-01"].values)
        legs.append(dict(weighting=w.upper(), leg=nm, mean=m, t=t, mean_2003=m3, t_2003=t3))
legs = pd.DataFrame(legs)
legs.to_csv(OUT / "w3_legs.csv", index=False)
print("\n=== W3 legs\n", legs.round(3).to_string(index=False))

# =================================================================== W4  residual MFD sort
d = df.dropna(subset=["absfc", "extremity", "ivol_capm_21d"]).copy()
def resid(g):
    X = np.column_stack([np.ones(len(g)), g.absfc.rank(pct=True), g.extremity.rank(pct=True), g.ivol_capm_21d.rank(pct=True)])
    y = g.mfd.rank(pct=True).values
    return pd.Series(y - X @ np.linalg.lstsq(X, y, rcond=None)[0], index=g.index)
d["mfd_resid"] = d.groupby("date", group_keys=False).apply(resid)
r2 = d.groupby("date").apply(lambda g: np.corrcoef(g.mfd.rank(), g.mfd.rank() - g.mfd_resid * 0 - g.mfd_resid)[0, 1] ** 2)
for w in ["ew", "vw"]:
    r, _ = spread_row(sort_ret(d, "mfd_resid", 10, w), f"Residual MFD (net of |forecast|, extremity, IVOL), {w.upper()}")
    rows.append(r)

# =================================================================== W5  trading costs
cost_rows = []
for w in ["ew", "vw"]:
    dd = df[df.port.isin([1, 10])][["date", "permno", "port", "me", "ret", "bidaskhl_21d"]].copy()
    dd["wt"] = 1.0 if w == "ew" else dd.me
    dd["wt"] = dd.wt / dd.groupby(["date", "port"]).wt.transform("sum")
    dd["half_spread"] = dd.bidaskhl_21d.fillna(dd.groupby("date").bidaskhl_21d.transform("median")) / 2 * 100
    dates = np.sort(dd.date.unique())
    out = []
    for p in (1, 10):
        piv = dd[dd.port == p].pivot(index="date", columns="permno", values="wt").reindex(dates).fillna(0)
        hs = dd[dd.port == p].pivot(index="date", columns="permno", values="half_spread").reindex(dates)
        dw = piv.diff().abs()
        hs = hs.fillna(hs.shift(1)).fillna(dd.half_spread.median())
        out.append(pd.DataFrame({"turn": dw.sum(axis=1) / 2, "cost": (dw * hs).sum(axis=1)}, index=dates).iloc[1:])
    gross = sort_ret(df, "mfd", 10, w); gross = (gross[1] - gross[10]).iloc[1:]
    cost = out[0].cost + out[1].cost
    net = gross - cost.reindex(gross.index)
    for lab, a in [("full", "1900"), ("2003+", "2003-01-01")]:
        g, n_, c = gross[gross.index >= a], net[net.index >= a], cost[cost.index >= a]
        cost_rows.append(dict(weighting=w.upper(), period=lab, gross=g.mean(), t_gross=nw(g.values)[1],
                              cost=c.mean(), net=n_.mean(), t_net=nw(n_.values)[1],
                              turnover_low=out[0].turn.mean(), turnover_high=out[1].turn.mean()))
    if w == "ew":
        cost_series = pd.DataFrame({"gross": gross, "net": net})
costs = pd.DataFrame(cost_rows)
costs.to_csv(OUT / "w5_costs.csv", index=False)
print("\n=== W5 trading costs (%/month)\n", costs.round(3).to_string(index=False))

res = pd.DataFrame(rows)
res.to_csv(OUT / "w_sorts_summary.csv", index=False)
print("\n=== Sort-based tests (Low - High, %/month)\n", res.round(3).to_string(index=False))
for (w, nm), sp in dsort.items():
    sp.to_csv(OUT / f"w1_doublesort_{nm}_{w}.csv")

# =================================================================== W6  Table 1 under fat tails
def hill(x, frac=0.02):
    x = np.sort(np.asarray(x, float)[np.isfinite(x) & (np.asarray(x) > 0)])[::-1]
    k = max(int(frac * len(x)), 50)
    a = 1 / (np.mean(np.log(x[:k])) - np.log(x[k]))
    return a, a / np.sqrt(k)


t1 = {"RET (right tail)": df.ret.values, "RET (left tail)": -df.ret.values, "SIZE": df.market_equity.values,
      "ILLIQ": df.ami_126d.values, "TURN": df.turnover_126d.values, "IVOL": df.ivol_capm_21d.values,
      "MAX": df.rmax1_21d.values, "MFD": df.mfd.values}
afd = ROOT / "data" / "raw" / "green.csv"
if afd.exists():
    t1["AFD"] = pd.read_csv(afd, usecols=["disp"]).disp.values
tail_rows = []
for k, v in t1.items():
    v = v[np.isfinite(v)]
    a, se = hill(v)
    vv = v if "RET" not in k else v
    tail_rows.append(dict(variable=k, hill_alpha=a, se=se, mean=np.mean(vv), median=np.median(vv), sd=np.std(vv),
                          mad=np.mean(np.abs(vv - vv.mean())), mean_over_median=np.mean(vv) / np.median(vv) if np.median(vv) else np.nan,
                          moments_that_exist=("none above 1st" if a <= 2 else ("mean, variance" if a <= 4 else "up to 4th")) if a > 1 else "no finite mean"))
tails = pd.DataFrame(tail_rows)
tails.to_csv(OUT / "w6_table1_tails.csv", index=False)
print("\n=== W6 Table 1 variables: Hill alpha (top 2%)\n", tails.round(3).to_string(index=False))

# risk gradient by decile under different dispersion measures
g_rows = []
for p in range(1, 11):
    x = df.loc[df.port == p, "ret"].values
    dev = np.abs(x - x.mean())
    top = np.sort(dev)[::-1][: int(0.01 * len(dev))]
    q75, q25 = np.percentile(x, [75, 25])
    g_rows.append(dict(decile=p, sd=x.std(), mad=dev.mean(), iqr_sd=(q75 - q25) / 1.349,
                       mean=x.mean(), median=np.median(x),
                       var_share_top1pct=(top ** 2).sum() / (dev ** 2).sum(), mad_share_top1pct=top.sum() / dev.sum()))
grad = pd.DataFrame(g_rows).set_index("decile")
for c in ["sd", "mad", "iqr_sd"]:
    grad[c + "_rel_low"] = grad[c] / grad.loc[1, c]
grad.to_csv(OUT / "w6_risk_gradient.csv")
print("\n=== W6 dispersion by MFD decile (stock-month returns, %)\n", grad.round(3).to_string())

# sampling efficiency of STD vs MAD (block bootstrap of the monthly L-H series and of High-decile cross-sections)
dr = pd.read_csv(DER / "mfd_decile_returns.csv", parse_dates=["date"])
lh = -dr[(dr.port == "H-L") & (dr.date <= END)].pivot(index="date", columns="weighting", values="ret")


def sb_idx(n, b=6):
    idx = np.empty(n, int); idx[0] = rng.integers(n); new = rng.random(n) < 1 / b; j = rng.integers(n, size=n)
    for i in range(1, n):
        idx[i] = j[i] if new[i] else (idx[i - 1] + 1) % n
    return idx


eff = []
for w in ["ew", "vw"]:
    x = lh[w].values
    sds, mads = [], []
    for _ in range(4000):
        y = x[sb_idx(len(x))]
        sds.append(y.std()); mads.append(np.mean(np.abs(y - y.mean())))
    sds, mads = np.array(sds), np.array(mads)
    # Gaussian benchmark with same n
    gs = rng.standard_normal((4000, len(x)))
    g_sd, g_mad = gs.std(axis=1), np.abs(gs - gs.mean(axis=1, keepdims=True)).mean(axis=1)
    eff.append(dict(series=f"L-H {w.upper()}", cv_sd=sds.std() / sds.mean(), cv_mad=mads.std() / mads.mean(),
                    gaussian_cv_sd=g_sd.std() / g_sd.mean(), gaussian_cv_mad=g_mad.std() / g_mad.mean(),
                    sd_hi_lo=np.percentile(sds, [2.5, 97.5]).tolist(), mad_hi_lo=np.percentile(mads, [2.5, 97.5]).tolist()))
    # rolling 60m
    s = lh[w]
    roll = pd.DataFrame({"sd": s.rolling(60).std(), "mad": s.rolling(60).apply(lambda v: np.mean(np.abs(v - v.mean())), raw=True)})
    roll.to_csv(OUT / f"w6_rolling_sd_mad_{w}.csv")
eff = pd.DataFrame(eff)
eff.to_csv(OUT / "w6_estimator_efficiency.csv", index=False)
print("\n=== W6 sampling CV of STD vs MAD (block bootstrap)\n", eff.round(4).to_string(index=False))
cost_series.to_csv(OUT / "w5_ew_gross_net_series.csv")
print("done")
