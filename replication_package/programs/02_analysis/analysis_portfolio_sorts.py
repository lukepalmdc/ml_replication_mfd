"""
Table 3 of "Machine Forecast Disagreement": univariate decile sorts on MFD.

The script with this name in the authors' replication package is empty, so this version was
written for the replication. It relies on the authors' helper functions (helper.py):
  - do_portfolio_sort: decile breakpoints computed from all stocks (bps = ""), at least 10 stocks a month
  - do_strategy_overview: EW/VW decile returns over month t+1, the H-L spread, and alphas from
    time-series regressions on CAPM, FF6, HXZ (q5), SY and DHS factors (factors lined up with the holding month)
  - Newey-West t-statistics with 6 lags (helper.maxlags)

Outputs go to results/replication/ so the authors' original results/ files stay untouched:
  tab3_<sample>.tex / .csv, and tab3_comparison.csv (ours vs. the paper, paper-matched sample)

Samples:
  paper : portfolios formed 1976-08 .. 2022-11 (returns through 2022-12); end date read off the paper's Figure 1 (digitized)
  full  : portfolios formed 1976-08 .. 2025-11 (extension). The SY and DHS factor series end in
          2016-12 and 2018-12, so in this sample their alphas cover only the overlapping months.
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from helper import (DATA_MFD, DATA_RESULTS, bp_min_n, bps, do_strategy_overview,
                    get_factors, pfs)

OUT = Path(DATA_RESULTS) / "replication"
OUT.mkdir(parents=True, exist_ok=True)

SAMPLES = {"paper": "2022-11-30", "full": "2025-11-30"}
MODELS = ["CAPM", "FF6", "HXZ", "SY", "DHS"]
ROW_NAMES = {1: "Low", pfs: "High", "H-L": "H-L"}


def stars(t):
    a = abs(t)
    return "***" if a > 2.576 else "**" if a > 1.96 else "*" if a > 1.645 else ""


def tidy(strat):
    """helper output -> one row per portfolio, columns: ExRet, t, <model>, t_<model>."""
    df = pd.DataFrame(index=strat.index)
    df["Excess Return"] = strat["XRet"]
    df["t_Excess Return"] = strat["tval"]
    for m in MODELS:
        df[m] = strat[m]
        df["t_" + m] = strat["t_" + m]
    order = list(range(1, pfs + 1)) + ["H-L"]
    df = df.loc[order]
    df.index = [ROW_NAMES.get(i, str(i)) for i in df.index]
    return df


def to_latex(panels, fname):
    cols = ["Excess Return"] + MODELS
    lines = [r"\begin{tabular}{@{}l" + "c" * (2 * len(cols)) + "@{}}", r"\toprule"]
    for title, df in panels:
        lines.append(r"\multicolumn{%d}{l}{%s}\\" % (2 * len(cols) + 1, title))
        lines.append(r"\midrule")
        lines.append("&" + "&".join(f"{c}&t-stat" for c in cols) + r"\\")
        lines.append(r"\midrule")
        for name, row in df.iterrows():
            if name == "H-L":
                lines.append(r"\midrule")
            cells = []
            for c in cols:
                v, t = row[c], row["t_" + c]
                cells.append(f"{v:.2f}{stars(t)}&({t:.2f})")
            lines.append(name + "&" + "&".join(cells) + r"\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    Path(fname).write_text("\n".join(lines).replace("-", "{-}"))  # same minus style as the paper


def parse_paper_tab3(path):
    """Read the paper's Table 3 values from the authors' tab3.tex."""
    txt = Path(path).read_text()
    txt = txt.replace("{-}", "-")
    panels, cur = {}, None
    for line in txt.splitlines():
        if "Panel A" in line:
            cur = "ew"; panels[cur] = {}
        elif "Panel B" in line:
            cur = "vw"; panels[cur] = {}
        m = re.match(r"^(Low|\d|High|H-L)&(.*)\\\\", line.strip())
        if m and cur:
            nums = [float(x) for x in re.findall(r"-?\d+\.\d+", m.group(2))]
            panels[cur][m.group(1)] = nums
    cols = []
    for c in ["Excess Return"] + MODELS:
        cols += [c, "t_" + c]
    return {k: pd.DataFrame(v, index=cols).T for k, v in panels.items()}


def main():
    mfd = pd.read_parquet(Path(DATA_MFD) / "main_data.pq")
    mfd = mfd.dropna(subset=["ret_exc_lead1m", "mfd"])
    ap_factors = get_factors()

    results = {}
    for sample, end in SAMPLES.items():
        sub = mfd[mfd.date <= end]
        print(f"[{sample}] {sub.date.min():%Y-%m} .. {sub.date.max():%Y-%m}, "
              f"{sub.date.nunique()} months, {len(sub):,} stock-months")
        res = {}
        for w in ["ew", "vw"]:
            strat, _ = do_strategy_overview(sub.copy(), w, "mfd", ap_factors, pfs, bps, bp_min_n)
            res[w] = tidy(strat)
            res[w].to_csv(OUT / f"tab3_{sample}_{w}.csv")
        results[sample] = res
        to_latex([("Panel A: Equal-Weighted Portfolios", res["ew"]),
                  ("Panel B: Value-Weighted Portfolios", res["vw"])],
                 OUT / f"tab3_{sample}.tex")
        print(res["ew"].loc[["Low", "High", "H-L"]].round(2).to_string())
        print(res["vw"].loc[["Low", "High", "H-L"]].round(2).to_string())

    # comparison with the paper (paper-matched sample)
    paper = parse_paper_tab3(Path(DATA_RESULTS) / "tab3.tex")
    comp = []
    for w in ["ew", "vw"]:
        for row in ["Low", "High", "H-L"]:
            for c in ["Excess Return"] + MODELS:
                comp.append({"weighting": w, "portfolio": row, "measure": c,
                             "paper": paper[w].loc[row, c], "ours": results["paper"][w].loc[row, c],
                             "paper_t": paper[w].loc[row, "t_" + c],
                             "ours_t": results["paper"][w].loc[row, "t_" + c]})
    comp = pd.DataFrame(comp)
    comp.to_csv(OUT / "tab3_comparison.csv", index=False)
    print("\nH-L spread, paper vs ours (paper-matched sample):")
    print(comp[comp.portfolio == "H-L"].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
