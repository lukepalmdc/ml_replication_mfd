"""
Second WRDS pull for the "Machine Forecast Disagreement" replication.

1. Analyst forecast dispersion (AFD), in the style of Jeremiah Green's characteristics code:
     disp = stdev(FY1 EPS forecasts) / |mean FY1 EPS forecast|
   from I/B/E/S summary statistics (ibes.statsum_epsus, fpi='1'), mapped to CRSP permno
   with the WRDS I/B/E/S-CRSP link table. DATE = month-end of the I/B/E/S statistical
   period, i.e. information known at month t (same timing as the MFD date t).
   -> replication_package/data/raw/green.csv   (columns: DATE [YYYYMMDD], permno, disp)

2. Compustat exchange code from the JKP table (needed for NYSE breakpoints in sorts)
   -> replication_package/data/raw/comp_exchg.csv  (permno, date, comp_exchg)

Run:   python get_extra_wrds.py   (prompts for WRDS login unless .pgpass exists)
"""

from pathlib import Path

import numpy as np
import pandas as pd
import wrds

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "replication_package" / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)


def get_link(db):
    """WRDS I/B/E/S ticker <-> CRSP permno link (best score only)."""
    for lib in ("wrdsapps_link_crsp_ibes", "wrdsapps"):
        try:
            link = db.raw_sql(f"SELECT ticker, permno, sdate, edate, score FROM {lib}.ibcrsphist")
            print(f"Using link table {lib}.ibcrsphist: {len(link):,} rows")
            break
        except Exception as e:  # table location differs across WRDS setups
            print(f"{lib}.ibcrsphist not available ({type(e).__name__})")
    else:
        raise SystemExit("Could not find the I/B/E/S-CRSP link table (ibcrsphist).")
    link = link.dropna(subset=["permno"])
    link = link[link.score <= 5]  # WRDS scores: 1 = best match, 6 = no CUSIP/name match
    link["sdate"] = pd.to_datetime(link.sdate)
    link["edate"] = pd.to_datetime(link.edate)
    return link


def get_afd(db):
    ibes = db.raw_sql(
        """
        SELECT ticker, statpers, numest, meanest, stdev
        FROM ibes.statsum_epsus
        WHERE fpi = '1' AND measure = 'EPS'
        """,
        date_cols=["statpers"],
    )
    print(f"I/B/E/S summary rows: {len(ibes):,}")

    link = get_link(db)
    m = ibes.merge(link, on="ticker")
    m = m[(m.statpers >= m.sdate) & (m.statpers <= m.edate)]
    # keep the best-scoring link per ticker-month
    m = m.sort_values(["ticker", "statpers", "score"]).drop_duplicates(["ticker", "statpers"])

    m["disp"] = m.stdev / m.meanest.abs()
    m.loc[m.meanest == 0, "disp"] = np.nan
    m["DATE"] = m.statpers + pd.offsets.MonthEnd(0)
    # one value per permno-month (latest statistical period in the month)
    m = m.sort_values(["permno", "DATE", "statpers"]).drop_duplicates(["permno", "DATE"], keep="last")
    out = m[["DATE", "permno", "disp", "numest"]].copy()
    out["DATE"] = out.DATE.dt.strftime("%Y%m%d").astype(int)
    out["permno"] = out.permno.astype(int)
    out.to_csv(RAW / "green.csv", index=False)
    print(f"green.csv: {len(out):,} rows, {out.disp.notna().sum():,} with dispersion")


def get_comp_exchg(db):
    cols = set(db.describe_table("contrib", "global_factor")["name"].str.lower())
    if "comp_exchg" not in cols:
        print("comp_exchg not in contrib.global_factor; skipped")
        return
    df = db.raw_sql(
        """
        SELECT permno, date, comp_exchg
        FROM contrib.global_factor
        WHERE excntry = 'USA'
          AND common = 1 AND exch_main = 1 AND primary_sec = 1 AND obs_main = 1
        """,
        date_cols=["date"],
    )
    df["date"] = df.date.dt.strftime("%Y%m%d").astype(int)
    df.to_csv(RAW / "comp_exchg.csv", index=False)
    print(f"comp_exchg.csv: {len(df):,} rows")


def main():
    db = wrds.Connection()
    get_afd(db)
    get_comp_exchg(db)
    db.close()
    print("Done.")


if __name__ == "__main__":
    main()
