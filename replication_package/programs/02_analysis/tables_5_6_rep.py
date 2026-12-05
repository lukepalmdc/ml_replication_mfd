"""
Tables 5 and 6 of "Machine Forecast Disagreement", rebuilt on our data (paper sample, formation 1976-08 .. 2022-11).

Table 5: bivariate dependent sorts. Each month, stocks are sorted into deciles of a control, then into MFD deciles
         within each control decile; the MFD decile returns are averaged across the control deciles. Reported:
         H-L (High-MFD minus Low-MFD) return and its FF6 alpha, EW and VW, Newey-West t (6 lags).
         The authors' script for this table (analysis_portfolio_sorts.py) is empty in the package; the sort follows
         their helper (ecdf / do_portfolio_sort / do_bivariate_sorts_controlling, "dependent"). The package does not
         say how many control groups were used, so 10 x 10 (the main design) and 5 x 10 are both reported.

Table 6: Fama-MacBeth regressions, a direct port of the authors' analysis_fama_macbeth.py: all regressors winsorised
         at 0.5/99.5% over the pooled panel, then standardised cross-sectionally each month; linearmodels FamaMacBeth
         with Newey-West kernel covariance. Columns 1-3 excess returns, column 4 industry-adjusted, column 5
         DGTW-adjusted.
         Differences from the authors (their benchmark file dgtw_ff48_returns.pq is not in the package):
           * industry adjustment = minus the Fama-French 48-industry value-weighted return (Ken French library),
             industries from SIC codes in usa.csv mapped with French's Siccodes48 definitions;
           * DGTW adjustment = minus a characteristic benchmark we build: NYSE size quintiles, then book-to-market
             quintiles within size, then momentum (ret_12_1) quintiles within those, value-weighted, rebuilt monthly.
             The original DGTW benchmark uses industry-adjusted B/M and annual (June) formation, so this is an
             approximation.

Outputs: results/replication/paper_sample/{tab5,tab6}.tex, tab5_*.csv, tab6.csv, tab5_comparison.csv, tab6_comparison.csv
Run from replication_package/:  .venv/Scripts/python.exe programs/02_analysis/tables_5_6_rep.py
"""
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from linearmodels import FamaMacBeth

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from helper import get_factors, mapper, maxlags, read_dataset  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "replication" / "paper_sample"
OUT.mkdir(parents=True, exist_ok=True)
END = "2022-11-30"
CONTROLS = ["SUE", "AG", "MOM", "ILLIQ", "OP", "IVOL", "BETA", "SIZE", "BM", "MAX", "TURN", "STR"]


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ data
def load_panel():
    m = pd.read_parquet(ROOT / "data" / "mfd" / "main_data.pq")
    m = m[m.date <= END].dropna(subset=["mfd"])
    cols = [mapper[c] for c in CONTROLS]
    ch = pd.read_parquet(ROOT / "data" / "derived" / "JKP_chars.pq", columns=cols)
    ch = ch.reset_index()
    ch["date"] = pd.to_datetime(ch["date"].astype(str), format="%Y%m%d").dt.to_period("M").dt.to_timestamp("M")
    m["date"] = m["date"].dt.to_period("M").dt.to_timestamp("M")
    p = m.merge(ch[["date", "permno"] + cols], on=["date", "permno"], how="inner")
    log(f"panel: {p.date.min():%Y-%m} .. {p.date.max():%Y-%m}, {len(p):,} stock-months")
    return p


def ecdf_port(df, keys, col, n):
    """The authors' ecdf(): dense percentile rank, lowest value forced into portfolio 1, ceil(cdf * n)."""
    r = df.groupby(keys)[col].rank(method="dense", pct=True)
    mn = r.groupby([df[k] for k in keys]).transform("min")
    r = r.where(r != mn, 1e-8)
    return np.maximum(np.ceil(r * n), 1).astype(int)


def nw(y, X=None):
    X = np.ones((len(y), 1)) if X is None else sm.add_constant(X)
    r = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    return r.params.iloc[0] if hasattr(r.params, "iloc") else r.params[0], (r.tvalues.iloc[0] if hasattr(r.tvalues, "iloc") else r.tvalues[0])


# ------------------------------------------------------------------ Table 5
def table5(p, ff6, n_c):
    rows = []
    for c in CONTROLS:
        col = mapper[c]
        d = p.dropna(subset=[col]).copy()
        d = d[d.groupby("date").permno.transform("size") >= n_c]
        d["pc"] = ecdf_port(d, ["date"], col, n_c)
        d = d[d.groupby(["date", "pc"]).permno.transform("size") >= 10]
        d["pm"] = ecdf_port(d, ["date", "pc"], "mfd", 10)
        d = d.dropna(subset=["ret_exc_lead1m"])
        d["rw"] = d.ret_exc_lead1m * d.me
        g = d.groupby(["date", "pc", "pm"])
        cell = pd.DataFrame({"ew": g.ret_exc_lead1m.mean(), "vw": g.rw.sum() / g.me.sum()}) * 100
        avg = cell.groupby(["date", "pm"]).mean().unstack("pm")
        row = {"control": c, "n_c": n_c}
        for w in ["ew", "vw"]:
            hl = (avg[w][10] - avg[w][1]).dropna()
            row[f"{w}_hl"], row[f"{w}_hl_t"] = nw(hl.values)
            per = hl.index.to_period("M") + 1  # factors of the holding month
            f = ff6.reindex(per)
            ok = f.notna().all(axis=1).values
            row[f"{w}_ff6"], row[f"{w}_ff6_t"] = nw(hl.values[ok], f.values[ok])
        rows.append(row)
        log(f"  T5 {n_c}x10 {c:6s} EW {row['ew_hl']:+.2f} ({row['ew_hl_t']:+.2f})  VW {row['vw_hl']:+.2f} ({row['vw_hl_t']:+.2f})")
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ benchmarks for Table 6
def sic_to_ff48():
    rng = []
    ind = None
    for line in (ROOT / "data" / "external" / "ff48" / "Siccodes48.txt").read_text().splitlines():
        m = re.match(r"^\s*(\d+)\s+\S+", line)
        r = re.match(r"^\s+(\d{4})-(\d{4})", line)
        if r and ind is not None:
            rng.append((int(r.group(1)), int(r.group(2)), ind))
        elif m:
            ind = int(m.group(1))
    return rng


def industry_benchmark(p):
    sic = pd.read_csv(ROOT / "data" / "raw" / "usa.csv", usecols=["permno", "eom", "sic"], dtype={"sic": "float64"})
    sic["date"] = pd.to_datetime(sic.eom.astype(str), format="%Y%m%d").dt.to_period("M").dt.to_timestamp("M")
    sic = sic.dropna(subset=["permno", "sic"]).drop_duplicates(["permno", "date"])[["permno", "date", "sic"]]
    rng = sic_to_ff48()
    s = sic.sic.astype(int).values
    ind = np.full(len(s), np.nan)
    for lo, hi, k in rng:
        ind[(s >= lo) & (s <= hi) & np.isnan(ind)] = k
    sic["ff48"] = ind
    ff48 = read_dataset("48_Industry_Portfolios")  # first block = value-weighted, decimals
    ff48 = ff48.where(ff48 > -0.99)
    ff48.columns = range(1, 49)
    rf = get_factors()["RF"].RF
    ff48 = ff48.sub(rf, axis=0)  # excess industry return
    long = ff48.stack().rename("ind_exc").reset_index()
    long.columns = ["per", "ff48", "ind_exc"]
    long["date"] = (long.per - 1).dt.to_timestamp("M")  # holding month t+1 -> formation date t
    x = p[["date", "permno"]].merge(sic[["permno", "date", "ff48"]], on=["permno", "date"], how="left")
    x = x.merge(long[["date", "ff48", "ind_exc"]], on=["date", "ff48"], how="left")
    log(f"  industry benchmark matched for {x.ind_exc.notna().mean():.1%} of stock-months")
    return x[["date", "permno", "ind_exc"]]


def dgtw_benchmark(p):
    ex = pd.read_parquet(ROOT / "data" / "derived" / "exchcd.pq").dropna(subset=["permno"])
    ex["date"] = pd.to_datetime(ex.date.astype(int).astype(str), format="%Y%m%d").dt.to_period("M").dt.to_timestamp("M")
    ex = ex.drop_duplicates(["permno", "date"])
    d = p[["date", "permno", "me", "be_me", "ret_12_1", "ret_exc_lead1m", "market_equity"]].merge(
        ex[["permno", "date", "crsp_exchcd"]], on=["permno", "date"], how="left")
    d = d.dropna(subset=["market_equity", "be_me", "ret_12_1"])

    def nyse_q(g):
        bp = g.loc[g.crsp_exchcd == 1, "market_equity"].quantile([.2, .4, .6, .8]).values
        if len(bp) < 4 or np.isnan(bp).any():
            bp = g.market_equity.quantile([.2, .4, .6, .8]).values
        return pd.Series(np.searchsorted(bp, g.market_equity.values, side="right") + 1, index=g.index)

    d["s"] = d.groupby("date", group_keys=False).apply(nyse_q)
    d["b"] = d.groupby(["date", "s"]).be_me.transform(lambda x: pd.qcut(x.rank(method="first"), 5, labels=False) + 1)
    d["mo"] = d.groupby(["date", "s", "b"]).ret_12_1.transform(lambda x: pd.qcut(x.rank(method="first"), 5, labels=False) + 1 if len(x) >= 5 else 1)
    r = d.dropna(subset=["ret_exc_lead1m"]).copy()
    r["rw"] = r.ret_exc_lead1m * r.me
    g = r.groupby(["date", "s", "b", "mo"])
    bench = (g.rw.sum() / g.me.sum()).rename("dgtw_exc").reset_index()
    out = d.merge(bench, on=["date", "s", "b", "mo"], how="left")
    log(f"  DGTW benchmark matched for {out.dgtw_exc.notna().mean():.1%} of stock-months with size/BM/MOM")
    return out[["date", "permno", "dgtw_exc"]]


# ------------------------------------------------------------------ Table 6
def table6(p):
    d = p.copy()
    d = d.merge(industry_benchmark(d), on=["date", "permno"], how="left")
    d = d.merge(dgtw_benchmark(d), on=["date", "permno"], how="left")
    d["ret_exc_lead1m_ff48"] = d.ret_exc_lead1m - d.ind_exc
    d["ret_exc_lead1m_dgtw"] = d.ret_exc_lead1m - d.dgtw_exc
    d = d.drop(columns=["ind_exc", "dgtw_exc", "mfd_mean"])
    yc = ["ret_exc_lead1m", "ret_exc_lead1m_ff48", "ret_exc_lead1m_dgtw"]
    xc = [c for c in d.columns if c not in yc + ["date", "permno"]]
    for c in xc:  # authors: pooled winsorisation 0.5/99.5, then monthly z-scores
        lo, hi = d[c].quantile([0.005, 0.995])
        d[c] = d[c].clip(lo, hi)
        d[c] = d.groupby("date")[c].transform(lambda x: (x - x.mean()) / x.std())
    d = d.sort_values(["date", "permno"]).set_index(["permno", "date"])
    specs = [(["MFD", "BETA", "SIZE", "BM", "MOM"], "ret_exc_lead1m"),
             (["MFD", "BETA", "SIZE", "BM", "AG", "OP", "MOM"], "ret_exc_lead1m"),
             (["MFD"] + [c for c in ["SUE", "AG", "MOM", "ILLIQ", "OP", "IVOL", "BETA", "SIZE", "BM", "MAX", "TURN", "STR"]], "ret_exc_lead1m"),
             (["MFD", "SUE", "AG", "MOM", "ILLIQ", "OP", "IVOL", "BETA", "SIZE", "BM", "MAX", "TURN", "STR"], "ret_exc_lead1m_ff48"),
             (["MFD", "SUE", "AG", "MOM", "ILLIQ", "OP", "IVOL", "BETA", "SIZE", "BM", "MAX", "TURN", "STR"], "ret_exc_lead1m_dgtw")]
    res = []
    for k, (ctrl, y) in enumerate(specs, 1):
        cols = [mapper[c] for c in ctrl]
        t = d[cols + [y]].dropna()
        X = t[cols].copy()
        X["Const"] = 1.0
        r = FamaMacBeth(t[y] * 100, X).fit(cov_type="kernel", kernel="newey-west")
        for c in ["Const"] + ctrl:
            v = "Const" if c == "Const" else mapper[c]
            res.append(dict(col=k, var=c, coef=r.params[v], t=r.tstats[v], nobs=int(r.nobs)))
        log(f"  T6 col {k}: MFD {r.params['mfd']:+.2f} (t {r.tstats['mfd']:+.2f}), n = {int(r.nobs):,}")
    return pd.DataFrame(res)


# ------------------------------------------------------------------ paper tables and LaTeX
def num(s):
    m = re.search(r"-?\d+(?:\.\d+)?", s.replace("{-}", "-").replace(",", ""))
    return float(m.group()) if m else np.nan


def parse_paper_t5():
    rows, cur = {}, None
    for line in (ROOT / "results" / "tab5.tex").read_text().splitlines():
        parts = line.rstrip("\\%").rstrip("\\").split("&")
        if len(parts) == 5 and parts[0] in CONTROLS:
            cur = parts[0]; rows[cur] = [num(x) for x in parts[1:]]
        elif len(parts) == 5 and parts[0] == "" and cur and "(" in line:
            rows[cur] += [num(x) for x in parts[1:]]; cur = None
    return pd.DataFrame(rows, index=["ew_hl", "ew_ff6", "vw_hl", "vw_ff6", "ew_hl_t", "ew_ff6_t", "vw_hl_t", "vw_ff6_t"]).T


def parse_paper_t6():
    out, cur = [], None
    for line in (ROOT / "results" / "tab6.tex").read_text().splitlines():
        parts = line.rstrip("%").rstrip("\\").split("&")
        if len(parts) == 6 and parts[0] and parts[0] not in ("Observations",) and "Return" not in line:
            cur = parts[0]
            for k, v in enumerate(parts[1:], 1):
                out.append(dict(col=k, var=cur, coef=num(v)))
        elif len(parts) == 6 and parts[0] == "" and cur and "(" in line:
            for k, v in enumerate(parts[1:], 1):
                for o in out:
                    if o["var"] == cur and o["col"] == k:
                        o["t"] = num(v)
    return pd.DataFrame(out).dropna(subset=["coef"])


def stars(t):
    a = abs(t)
    return "***" if a > 2.576 else "**" if a > 1.96 else "*" if a > 1.645 else ""


def f(v):
    return f"{v:.2f}".replace("-", "{-}")


def write_t5(t5, fname):
    L = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
         r"&\multicolumn{2}{c}{Equal{-}Weighted}&\multicolumn{2}{c}{Value{-}Weighted}\\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
         r"&H{-}L&FF6&H{-}L&FF6\\", r"\midrule"]
    for _, r in t5.iterrows():
        L.append(r["control"] + "&" + "&".join(f(r[k]) + stars(r[k + "_t"]) for k in ["ew_hl", "ew_ff6", "vw_hl", "vw_ff6"]) + r"\\")
        L.append("&" + "&".join("(" + f(r[k + "_t"]) + ")" for k in ["ew_hl", "ew_ff6", "vw_hl", "vw_ff6"]) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    Path(fname).write_text("\n".join(L))


def write_t6(t6, fname):
    order = ["Const", "MFD", "BETA", "SIZE", "BM", "MOM", "AG", "OP", "SUE", "ILLIQ", "IVOL", "MAX", "TURN", "STR"]
    heads = ["Excess Return"] * 3 + ["Industry{-}adj. Return", "DGTW{-}adj. Return"]
    L = [r"\begin{tabular}{@{}lccccc@{}}", r"\toprule", "&" + "&".join(heads) + r"\\", r"\midrule"]
    for v in order:
        s = t6[t6["var"] == v].set_index("col")
        L.append(v + "&" + "&".join(f(s.coef[k]) + stars(s.t[k]) if k in s.index else "" for k in range(1, 6)) + r"\\")
        L.append("&" + "&".join("(" + f(s.t[k]) + ")" if k in s.index else "" for k in range(1, 6)) + r"\\")
    n = t6.groupby("col").nobs.first()
    L += [r"\cmidrule{1-6}", "Observations&" + "&".join(f"{n[k]:,}" for k in range(1, 6)) + r"\\", r"\bottomrule", r"\end{tabular}"]
    Path(fname).write_text("\n".join(L))


def main():
    p = load_panel()
    ff6 = get_factors()["FF6"]

    log("Table 5")
    t5 = pd.concat([table5(p, ff6, 10), table5(p, ff6, 5)])
    t5.to_csv(OUT / "tab5_all_designs.csv", index=False)
    paper5 = parse_paper_t5()
    comp = []
    for n_c, g in t5.groupby("n_c"):
        g = g.set_index("control")
        for c in CONTROLS:
            for k in ["ew_hl", "ew_ff6", "vw_hl", "vw_ff6"]:
                comp.append(dict(design=f"{n_c}x10", control=c, stat=k, paper=paper5.loc[c, k], ours=g.loc[c, k],
                                 paper_t=paper5.loc[c, k + "_t"], ours_t=g.loc[c, k + "_t"]))
    comp = pd.DataFrame(comp)
    comp["abs_gap"] = (comp.ours - comp.paper).abs()
    comp.to_csv(OUT / "tab5_comparison.csv", index=False)
    log(comp.groupby("design").abs_gap.mean().round(3).rename("mean |ours - paper|").to_string())
    best = int(comp.groupby("design").abs_gap.mean().idxmin().split("x")[0])
    write_t5(t5[t5.n_c == 10], OUT / "tab5.tex")
    write_t5(t5[t5.n_c == 5], OUT / "tab5_5x10.tex")
    log(f"closest design to the paper: {best}x10")

    log("Table 6")
    t6 = table6(p)
    t6.to_csv(OUT / "tab6.csv", index=False)
    write_t6(t6, OUT / "tab6.tex")
    paper6 = parse_paper_t6()
    c6 = paper6.merge(t6, on=["col", "var"], suffixes=("_paper", "_ours"), how="left")
    c6.to_csv(OUT / "tab6_comparison.csv", index=False)
    log(c6[c6["var"] == "MFD"].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
