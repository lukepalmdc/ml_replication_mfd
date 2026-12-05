"""Sub-period performance of the MFD Low-minus-High trade (long low-MFD decile, short high-MFD decile).

Outputs results/replication/evt/subperiods.csv and subperiods.tex
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "replication" / "evt"

d = pd.read_csv(ROOT / "data" / "derived" / "mfd_decile_returns.csv", parse_dates=["date"])
lh = -d[d.port == "H-L"].pivot(index="date", columns="weighting", values="ret")

PERIODS = [("1976:08--1999:12", "1976-08-01", "1999-12-31"),
           ("2000:01--2022:11", "2000-01-01", "2022-11-30"),
           ("2003:01--2022:11", "2003-01-01", "2022-11-30"),
           ("Full paper sample 1976:08--2022:11", "1976-08-01", "2022-11-30"),
           ("Post-paper 2022:12--2025:11", "2022-12-01", "2025-11-30")]

rows = []
for w in ["vw", "ew"]:
    for label, a, b in PERIODS:
        x = lh.loc[a:b, w].dropna().values
        fit = sm.OLS(x, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
        rows.append(dict(weighting=w.upper(), period=label, months=len(x), mean=x.mean(),
                         nw_t=fit.tvalues[0], sharpe_ann=x.mean() / x.std() * np.sqrt(12)))
tab = pd.DataFrame(rows)
tab.to_csv(OUT / "subperiods.csv", index=False)

lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
         r"Weighting & Period & Months & Mean (\%/mo) & NW $t$ & Sharpe (ann.) \\", r"\midrule"]
for i, r in tab.iterrows():
    if i and r.weighting != tab.weighting[i - 1]:
        lines.append(r"\midrule")
    lines.append(f"{r.weighting} & {r.period} & {r.months} & {r['mean']:.2f} & {r.nw_t:.2f} & {r.sharpe_ann:.2f} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
note = (r"\par\footnotesize Low-minus-High MFD decile spread, formation months; Newey--West $t$ with 6 lags; "
        r"Sharpe = mean/sd $\times\sqrt{12}$.")
(OUT / "subperiods.tex").write_text("\n".join(lines) + "\n" + note + "\n", encoding="utf-8")
print(tab.round(2).to_string(index=False))
