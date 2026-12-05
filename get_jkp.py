"""
Pull the JKP (Jensen, Kelly & Pedersen 2023) U.S. stock-level panel from WRDS
for the "Machine Forecast Disagreement" replication.

Output: replication_package/data/raw/usa.csv
  - one row per stock-month, U.S. only, JKP standard screens applied
    (common=1, exch_main=1, primary_sec=1, obs_main=1)
  - identifier/filter columns used by process_stock_characteristics_returns.py
  - all 153 characteristics listed in Factor Details.xlsx
  - `date` written as integer YYYYMMDD (the prep script filters date >= 19660731)

Run:   pip install wrds        (once)
       python get_jkp.py       (prompts for your WRDS username/password + Duo)
"""

from pathlib import Path
import sys

import pandas as pd
import wrds

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "replication_package" / "data" / "raw"
OUT = RAW / "usa.csv"
FACTOR_DETAILS = RAW / "Factor Details.xlsx"

# Columns the replication code needs besides the characteristics
ID_COLS = [
    "id", "permno", "iid", "gvkey", "date", "eom", "excntry",
    "crsp_shrcd", "crsp_exchcd", "sic", "prc", "me", "market_equity",
    "ret_exc_lead1m", "ret_exc", "ret", "size_grp",
]

# Pull in chunks of years to keep memory use modest
YEAR_CHUNKS = [(y, min(y + 4, 2030)) for y in range(1960, 2031, 5)]


def main():
    chars = pd.read_excel(FACTOR_DETAILS)["abr_jkp"].dropna().tolist()
    print(f"{len(chars)} characteristics in Factor Details.xlsx")

    db = wrds.Connection()

    # Keep only columns that actually exist in the WRDS table
    available = set(db.describe_table("contrib", "global_factor")["name"].str.lower())
    wanted = list(dict.fromkeys(ID_COLS + chars))
    cols = [c for c in wanted if c in available]
    missing = [c for c in wanted if c not in available]
    if missing:
        print("Not in contrib.global_factor (skipped):", missing)
    missing_chars = [c for c in chars if c not in available]
    if missing_chars:
        print(f"WARNING: {len(missing_chars)} characteristics missing:", missing_chars)
    if "date" not in cols:
        sys.exit("No 'date' column in contrib.global_factor; cannot continue.")

    col_sql = ", ".join(cols)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        OUT.unlink()

    total = 0
    for start, end in YEAR_CHUNKS:
        sql = f"""
            SELECT {col_sql}
            FROM contrib.global_factor
            WHERE excntry = 'USA'
              AND common = 1 AND exch_main = 1 AND primary_sec = 1 AND obs_main = 1
              AND date BETWEEN '{start}-01-01' AND '{end}-12-31'
        """
        df = db.raw_sql(sql)
        if df.empty:
            print(f"{start}-{end}: 0 rows")
            continue
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y%m%d").astype(int)
        if "eom" in df:
            df["eom"] = pd.to_datetime(df["eom"]).dt.strftime("%Y%m%d").astype(int)
        df.to_csv(OUT, mode="a", header=total == 0, index=False)
        total += len(df)
        print(f"{start}-{end}: {len(df):,} rows (total {total:,})")

    db.close()
    print(f"Done: {total:,} rows, {len(cols)} columns -> {OUT}")


if __name__ == "__main__":
    main()
