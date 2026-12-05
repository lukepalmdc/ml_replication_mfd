"""Shared helpers for the hindsight / "is MFD really disagreement?" tests.

Data conventions follow the replication: formation month t (month-end date), return = excess return over t+1 (%).
Periods: paper sample 1976:08-2022:11, 2003:01-2022:11 and post-paper 2022:12-2025:11.
"""
import datetime
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[2]
DER = ROOT / "data" / "derived"
HD = ROOT / "data" / "hindsight"           # intermediate measures
OUT = ROOT / "results" / "hindsight"       # tables + figures
HD.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "programs" / "03_report"))

PAPER_END = pd.Timestamp("2022-11-30")
POST_END = pd.Timestamp("2025-11-30")
PERIODS = {"paper": ("1900-01-01", PAPER_END), "2003+": ("2003-01-01", PAPER_END),
           "post": ("2022-12-01", POST_END)}
M_FRAC = 76 / 153          # share of characteristics each "investor" sees in the paper


# ------------------------------------------------------------------ stats
def nw(x, lags=6):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 12:
        return np.nan, np.nan
    r = sm.OLS(x, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return r.params[0], r.tvalues[0]


# ------------------------------------------------------------------ data
def load_main():
    """Real MFD panel with next-month excess return (%) and market cap."""
    m = pd.read_parquet(ROOT / "data" / "mfd" / "main_data.pq")
    m = m[m.date <= POST_END].dropna(subset=["ret_exc_lead1m"])
    m["ret"] = m.ret_exc_lead1m * 100
    return m[["date", "permno", "mfd", "mfd_mean", "me", "ret"]]


def load_panel():
    """Rank-normalised characteristics aligned with the training target, sorted by date.

    Returns dict: X (float32 N x K), y (float64, may be NaN), date (datetime64), permno, cols,
    dates (unique sorted), slices {date: slice}.
    """
    X = pd.read_parquet(DER / "JKP_ranknorm.pq").reset_index()
    X["date"] = pd.to_datetime(X.date.astype(str), format="%Y%m%d") + pd.offsets.MonthEnd(0)
    r = pd.read_parquet(DER / "RET.pq").reset_index()
    r["date"] = pd.to_datetime(r.date.astype(str), format="%Y%m%d") + pd.offsets.MonthEnd(0)
    X = X.merge(r.rename(columns={"ret_exc_lead1m": "y"}), on=["date", "permno"], how="inner")
    X = X.dropna(subset=["y"]).sort_values(["date", "permno"]).reset_index(drop=True)
    cols = [c for c in X.columns if c not in ("date", "permno", "y")]
    out = dict(X=X[cols].to_numpy(np.float32), y=X.y.to_numpy(np.float64), date=X.date.to_numpy(),
               permno=X.permno.to_numpy(), cols=cols)
    d = X.date.to_numpy()
    dates, starts = np.unique(d, return_index=True)
    ends = np.append(starts[1:], len(d))
    out["dates"] = pd.DatetimeIndex(dates)
    out["slices"] = [slice(s, e) for s, e in zip(starts, ends)]
    return out


def winsorize_by_block(y, slices, q=0.01):
    """Winsorise the target month by month (1% / 99%), as in the authors' code."""
    y = y.copy()
    for s in slices:
        v = y[s]
        lo, hi = np.quantile(v, [q, 1 - q])
        y[s] = np.clip(v, lo, hi)
    return y


# ------------------------------------------------------------------ evaluation
def decile_spread(df, var, n=10, weight="ew"):
    """Monthly Low - High spread (% / month) from an n-tile sort on `var` (all-stock breakpoints)."""
    d = df.dropna(subset=[var, "ret"]).copy()
    d["q"] = d.groupby("date")[var].transform(lambda s: np.ceil(s.rank(method="first") / len(s) * n))
    if weight == "ew":
        r = d.groupby(["date", "q"]).ret.mean().unstack()
    else:
        d["rw"] = d.ret * d.me
        g = d.groupby(["date", "q"])
        r = (g.rw.sum() / g.me.sum()).unstack()
    return r[1.0] - r[float(n)]


def evaluate(measure, name, main=None, var="value"):
    """measure: DataFrame(date, permno, value). Returns tidy rows of L-H performance by period/weighting."""
    main = load_main() if main is None else main
    d = main.merge(measure[["date", "permno", var]], on=["date", "permno"], how="inner")
    rho = d.groupby("date")[[var, "mfd"]].apply(lambda g: g[var].corr(g.mfd, method="spearman")).mean()
    rows = []
    for w in ["ew", "vw"]:
        s = decile_spread(d, var, 10, w)
        for p, (a, b) in PERIODS.items():
            x = s[(s.index >= a) & (s.index <= b)]
            m, t = nw(x.values)
            rows.append(dict(measure=name, weighting=w.upper(), period=p, months=len(x), mean=m, t=t,
                             sharpe=x.mean() / x.std() * np.sqrt(12) if len(x) > 2 else np.nan,
                             spearman_with_mfd=rho, coverage=len(d) / len(main)))
    return rows


def append_summary(rows, path=OUT / "summary_measures.csv"):
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        old = old[~old.measure.isin(new.measure.unique())]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)
    return new


# ------------------------------------------------------------------ progress
class Bar:
    def __init__(self, total, label, width=28):
        self.total, self.label, self.width, self.t0 = max(total, 1), label, width, time.time()

    def show(self, done, note=""):
        f = min(done / self.total, 1)
        el = time.time() - self.t0
        eta = "--:--:--" if done == 0 else str(datetime.timedelta(seconds=int(el / done * (self.total - done))))
        bar = "#" * int(self.width * f) + "-" * (self.width - int(self.width * f))
        sys.stdout.write(f"\r{self.label} [{bar}] {done}/{self.total} {100*f:5.1f}% | "
                         f"{datetime.timedelta(seconds=int(el))} elapsed | ETA {eta} {note}".ljust(150))
        sys.stdout.flush()

    def close(self):
        sys.stdout.write("\n")
        sys.stdout.flush()


def log(msg, path=OUT / "run.log"):
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}  {msg}\n")
