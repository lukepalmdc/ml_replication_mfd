"""Feature importance for MFD, two questions:

A. What do the forecasting forests use?  Refit the 100 "investors" (paper spec, 200 trees: the validated cheaper copy,
   Spearman 0.87 with the 2000-tree MFD) at four refit dates (forecast years 1990, 2000, 2010, 2020) and average the
   impurity importance of each characteristic over the investors that see it.
B. What drives the disagreement?  Gradient-boosted trees predict the monthly percentile of MFD from the 153 rank-normalised
   characteristics (train on 70% of months, test on the rest); permutation importance = drop in test R^2 when a
   characteristic is shuffled.

Outputs: results/hindsight/importance_forecast.csv, importance_mfd.csv, figures/hs_importance.{png,pdf}
Run from replication_package/:  .venv/Scripts/python.exe programs/04_hindsight/feature_importance.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import HD, OUT, PAPER_END, ROOT, Bar, log  # noqa: E402
import run_rest as R  # noqa: E402  (panel, investor subsets, seeds: identical to the forest variants)

FIT_YEARS = [1990, 2000, 2010, 2020]
PARAMS = dict(max_depth=3, n_estimators=200, max_features=0.05, max_samples=0.05, min_samples_split=5)


def groups(cols):
    fd = pd.read_excel(ROOT / "data" / "raw" / "Factor Details.xlsx").dropna(subset=["abr_jkp"])
    g = fd.drop_duplicates("abr_jkp").set_index("abr_jkp")
    grp = {c: (g.group[c] if c in g.index and isinstance(g.group[c], str) else "Other") for c in cols}
    name = {c: (g.name_new[c] if c in g.index and isinstance(g.name_new[c], str) else c) for c in cols}
    return grp, name


def part_a(P):
    try:
        from sklearnex import patch_sklearn
        patch_sklearn(verbose=False)
    except Exception:
        pass
    from sklearn.ensemble import RandomForestRegressor
    X, yw, sl, dates, K = P["X"], P["y_w"], P["slices"], P["dates"], len(P["cols"])
    rng = np.random.default_rng(R.SEED)
    subsets, _ = R.investor_subsets(K, 100, rng)
    blocks = [b for b in range(0, len(dates) - R.WINDOW, R.FREQ) if dates[b + R.WINDOW].year in FIT_YEARS]
    rows = []
    bar = Bar(len(blocks) * 100, "A forests")
    for j, b in enumerate(blocks):
        win = slice(sl[b].start, sl[b + R.WINDOW - 1].stop)
        Xw, y = X[win], yw[win]
        yr = dates[b + R.WINDOW].year
        imp, seen = np.zeros(K), np.zeros(K)
        for k, S in enumerate(subsets):
            rf = RandomForestRegressor(n_jobs=-1, random_state=int(R.SEED % 100000 + 131 * b + k), **PARAMS)
            rf.fit(Xw[:, S], y)
            imp[S] += rf.feature_importances_
            seen[S] += 1
            bar.show(j * 100 + k + 1, f"| fit year {yr}: investor {k+1}/100")
        for c, i, s in zip(P["cols"], imp, seen):
            rows.append(dict(year=yr, feature=c, importance=i / max(s, 1), n_investors=int(s)))
    bar.close()
    a = pd.DataFrame(rows)
    a.to_csv(OUT / "importance_forecast_by_year.csv", index=False)
    return a


def part_b(P):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.inspection import permutation_importance
    m = pd.read_parquet(ROOT / "data" / "mfd" / "main_data.pq", columns=["date", "permno", "mfd"]).dropna()
    m["date"] = m.date + pd.offsets.MonthEnd(0)
    m = m[m.date <= PAPER_END]
    m["mfd_pct"] = m.groupby("date").mfd.rank(pct=True)
    key = pd.DataFrame({"date": P["date"], "permno": P["permno"], "row": np.arange(len(P["date"]))})
    d = key.merge(m[["date", "permno", "mfd_pct"]], on=["date", "permno"], how="inner")
    rng = np.random.default_rng(7)
    months = d.date.unique()
    test_m = set(rng.choice(months, int(len(months) * 0.3), replace=False))
    is_test = d.date.isin(test_m).to_numpy()
    tr = d[~is_test].sample(400_000, random_state=1)
    te = d[is_test].sample(60_000, random_state=2)
    Xtr, Xte = P["X"][tr.row.to_numpy()], P["X"][te.row.to_numpy()]
    log("B: fitting gradient boosting on MFD percentile ...")
    t0 = time.time()
    hgb = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.08, max_leaf_nodes=63, random_state=0)
    hgb.fit(Xtr, tr.mfd_pct.to_numpy())
    r2 = hgb.score(Xte, te.mfd_pct.to_numpy())
    log(f"B: test R^2 = {r2:.3f} ({time.time() - t0:.0f}s); permutation importance ...")
    pi = permutation_importance(hgb, Xte, te.mfd_pct.to_numpy(), n_repeats=3, random_state=0, n_jobs=-1)
    b = pd.DataFrame({"feature": P["cols"], "importance": pi.importances_mean, "sd": pi.importances_std})
    b["test_r2"] = r2
    return b


def main():
    P = R.panel()
    grp, name = groups(P["cols"])
    t0 = time.time()
    a = part_a(P)
    log(f"A done in {time.time() - t0:.0f}s")
    a_avg = a.groupby("feature").importance.mean().rename("importance").reset_index()
    a_avg["share"] = a_avg.importance / a_avg.importance.sum()
    b = part_b(P)
    b["share"] = b.importance.clip(lower=0) / b.importance.clip(lower=0).sum()
    for df, f in [(a_avg, "importance_forecast.csv"), (b, "importance_mfd.csv")]:
        df["group"] = df.feature.map(grp)
        df["name"] = df.feature.map(name)
        df.sort_values("share", ascending=False).to_csv(OUT / f, index=False)
    print(a_avg.sort_values("share", ascending=False).head(15).round(4).to_string(index=False))
    print(b.sort_values("share", ascending=False).head(15).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
