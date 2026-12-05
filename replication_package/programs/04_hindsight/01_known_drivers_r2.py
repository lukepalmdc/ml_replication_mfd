"""C2: How much of MFD is already-known stock characteristics?

Monthly cross-sectional regressions of rank(MFD) on ranks of:
  (a) IVOL
  (b) risk set: IVOL, MAX, SIZE, BETA, SPREAD, TURN
  (c) (b) + characteristic extremity + |mean forecast|
  (d) all 153 rank-normalised characteristics (linear)
  (e) all 153 characteristics and their absolute values (captures the V-shape: trees disagree at the edges)
MFD is by construction a deterministic function of the 153 characteristics, so (e) asks how much of it a
plain linear-plus-|x| function already recovers. The residual from (e) is then sorted: does the part of MFD
that is not a simple function of characteristics predict returns?
Outputs: results/hindsight/c2_r2.csv, c2_r2_by_year.csv, summary_measures.csv (residual measure)
"""
import numpy as np
import pandas as pd

from common import DER, OUT, HD, PAPER_END, Bar, append_summary, evaluate, load_main


def to_month_end(s):
    return pd.to_datetime(s.astype(str), format="%Y%m%d") + pd.offsets.MonthEnd(0)


main = load_main()
ch = pd.read_parquet(DER / "JKP_chars.pq", columns=["ivol_capm_21d", "rmax1_21d", "market_equity", "beta_60m",
                                                    "bidaskhl_21d", "turnover_126d"]).reset_index()
ch["date"] = to_month_end(ch.date)
ch = ch.rename(columns={c: "raw_" + c for c in ch.columns if c not in ("date", "permno")})
ext = pd.read_parquet(DER / "char_extremity.pq")
ext["date"] = to_month_end(ext.date)
rn = pd.read_parquet(DER / "JKP_ranknorm.pq").reset_index()
rn["date"] = to_month_end(rn.date)
K = [c for c in rn.columns if c not in ("date", "permno")]

d = (main.merge(ch, on=["date", "permno"], how="left").merge(ext, on=["date", "permno"], how="left")
     .merge(rn, on=["date", "permno"], how="inner"))
del rn
d["absfc"] = d.mfd_mean.abs()
RISK = ["raw_" + c for c in ["ivol_capm_21d", "rmax1_21d", "market_equity", "beta_60m", "bidaskhl_21d", "turnover_126d"]]
SPECS = {"(a) IVOL": ["raw_ivol_capm_21d"], "(b) risk set": RISK, "(c) risk + extremity + |forecast|": RISK + ["extremity", "absfc"],
         "(d) 153 characteristics": K, "(e) 153 chars + |chars|": K}


def r2(y, X):
    X = np.column_stack([np.ones(len(y)), X])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    return 1 - e.var() / y.var(), e


rows, resid = [], []
months = sorted(d.date.unique())
bar = Bar(len(months), "C2 monthly regressions")
for i, (dt, g) in enumerate(d.groupby("date")):
    y = g.mfd.rank(pct=True).to_numpy()
    rec = {"date": dt}
    for name, cols in SPECS.items():
        if cols is K:
            Xm = g[K].to_numpy(np.float64)
            if name.startswith("(e)"):
                Xm = np.hstack([Xm, np.abs(Xm)])
        else:
            gg = g[cols].rank(pct=True)
            gg = gg.fillna(gg.mean())
            Xm = gg.to_numpy()
        val, e = r2(y, Xm)
        rec[name] = val
        if name.startswith("(e)"):
            resid.append(pd.DataFrame({"date": dt, "permno": g.permno.to_numpy(), "value": e}))
    rows.append(rec)
    bar.show(i + 1, f"| {pd.Timestamp(dt):%Y-%m}")
bar.close()

r = pd.DataFrame(rows).set_index("date")
r.to_csv(OUT / "c2_r2_by_month.csv")
summary = pd.DataFrame({"paper sample": r[r.index <= PAPER_END].mean(), "2003+": r[(r.index >= "2003-01-01") & (r.index <= PAPER_END)].mean(),
                        "post-paper": r[r.index > PAPER_END].mean()})
summary.to_csv(OUT / "c2_r2.csv")
print("\n=== C2: average monthly R^2 of rank(MFD) on ...")
print(summary.round(3).to_string())

res = pd.concat(resid)
res.to_parquet(HD / "measure_c2_resid153.pq")
rows = evaluate(main[["date", "permno", "mfd"]].rename(columns={"mfd": "value"}), "Real MFD (paper)", main)
rows += evaluate(res, "MFD residual after 153 chars + |chars| (C2)", main)
s = append_summary(rows)
print("\n=== Low - High spreads (% / month)")
print(s[s.measure.isin(["Real MFD (paper)", "MFD residual after 153 chars + |chars| (C2)"])].round(3).to_string(index=False))
