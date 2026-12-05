"""
Low-memory version of process_stock_characteristics_returns.py
(same filters, same rank normalization, same output files).

Differences from the authors' script, made only to fit in ~12 GB RAM:
  - usa.csv is read in chunks and filtered chunk by chunk
  - characteristics are stored as float32
  - rank normalization is done month by month

Outputs (data/derived/): RET.pq, MKTEQ.pq, JKP_chars.pq, JKP_ranknorm.pq
"""

from pathlib import Path
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_DERIVED = ROOT / "data" / "derived"
DATA_DERIVED.mkdir(parents=True, exist_ok=True)

jkp = pd.read_excel(DATA_RAW / "Factor Details.xlsx")["abr_jkp"].dropna().tolist()
filter_cols = ["date", "permno", "crsp_shrcd", "crsp_exchcd", "sic", "prc"]
other_cols = ["ret_exc_lead1m"]
usecols = list(dict.fromkeys(filter_cols + other_cols + jkp))  # market_equity, prc are also chars

dtypes = {c: "float32" for c in jkp}
dtypes.update({"sic": "float64", "prc": "float64", "market_equity": "float64",
               "ret_exc_lead1m": "float64", "permno": "float64", "date": "int64",
               "crsp_shrcd": "float64", "crsp_exchcd": "float64"})

t0 = time.time()
kept, n_read = [], 0
for chunk in pd.read_csv(DATA_RAW / "usa.csv", usecols=usecols, dtype=dtypes, chunksize=250_000):
    n_read += len(chunk)
    # Keep only common stocks listed in the three prime exchanges
    chunk = chunk[chunk.crsp_shrcd.isin([10, 11])]
    chunk = chunk[chunk.crsp_exchcd.isin([1, 2, 3])]
    # Remove utility and financial stocks (same string logic as the original)
    sic = chunk.sic.astype(str)
    chunk = chunk[(sic.str[0] != "6") & (sic.str[:2] != "49")]
    # Remove stocks with price not higher than 5
    chunk = chunk[chunk.prc > 5]
    # Drop observations before July 1966
    chunk = chunk[chunk.date >= 19660731]
    chunk = chunk.dropna(subset=["permno"])
    kept.append(chunk)
    print(f"read {n_read:,} rows, kept {sum(len(k) for k in kept):,}  ({time.time()-t0:.0f}s)", flush=True)

usa = pd.concat(kept, ignore_index=True)
del kept
usa["permno"] = usa.permno.astype("int64")
usa = usa.set_index(["date", "permno"]).sort_index()
print(f"Filtered panel: {len(usa):,} stock-months, {usa.index.get_level_values(0).nunique()} months")

usa[["ret_exc_lead1m"]].to_parquet(DATA_DERIVED / "RET.pq")
usa[["market_equity"]].astype("float64").to_parquet(DATA_DERIVED / "MKTEQ.pq")

chars = usa[jkp]
del usa
chars.to_parquet(DATA_DERIVED / "JKP_chars.pq")

# Rank normalization, month by month (identical to the original charNorm):
#   fill missing with cross-sectional median -> rank / count -> scale to [-1, 1] -> NaN to 0
vals = chars.to_numpy(dtype="float32", copy=True)
dates = chars.index.get_level_values(0).to_numpy()
bounds = np.flatnonzero(np.r_[True, dates[1:] != dates[:-1], True])
for s, e in zip(bounds[:-1], bounds[1:]):
    block = pd.DataFrame(vals[s:e])
    block = block.fillna(block.median())
    vals[s:e] = (2 * block.rank() / block.count() - 1).to_numpy(dtype="float32")
vals = np.nan_to_num(vals, nan=0.0)
ranknorm = pd.DataFrame(vals, index=chars.index, columns=jkp)
ranknorm.to_parquet(DATA_DERIVED / "JKP_ranknorm.pq")
print(f"Done in {time.time()-t0:.0f}s. Wrote RET, MKTEQ, JKP_chars, JKP_ranknorm to {DATA_DERIVED}")
