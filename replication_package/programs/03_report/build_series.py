"""Monthly MFD decile portfolio returns (EW and VW) for the full sample, built with the
authors' helper functions exactly as in do_strategy_overview (all-stock breakpoints,
10 deciles, returns in % over month t+1, dated at formation month t).

Output: data/derived/mfd_decile_returns.csv   columns: date, weighting, port (1..10, H-L), ret
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "programs" / "02_analysis"))
from helper import bp_min_n, bps, do_portfolio_sort, do_portfolio_stats, pfs  # noqa: E402

mfd = pd.read_parquet(ROOT / "data" / "mfd" / "main_data.pq").dropna(subset=["ret_exc_lead1m", "mfd"])
sorted_ = do_portfolio_sort(mfd.copy(), "mfd", "port", pfs, bps, bp_min_n)
sorted_["port"] = sorted_.port.astype(int)

out = []
for w in ["ew", "vw"]:
    r = sorted_.groupby(["date", "port"]).apply(lambda x: do_portfolio_stats(x, w, "ret_exc_lead1m", "me")) * 100
    r = r.unstack()
    r["H-L"] = r[pfs] - r[1]
    r = r.stack().rename("ret").reset_index()
    r["weighting"] = w
    out.append(r)
out = pd.concat(out)[["date", "weighting", "port", "ret"]]
out.to_csv(ROOT / "data" / "derived" / "mfd_decile_returns.csv", index=False)

# per-stock decile membership, for the stock-level tail analysis
sorted_[["date", "permno", "port", "mfd", "me", "ret_exc_lead1m"]].to_parquet(
    ROOT / "data" / "derived" / "mfd_deciles_stock_level.pq")
print(out.groupby(["weighting", "port"]).ret.mean().unstack().round(2))
