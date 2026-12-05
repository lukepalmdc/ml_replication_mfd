"""Runner for the remaining hindsight / "is MFD really disagreement?" tests, with progress bars and resume.

Tasks (in order; each is skipped if its output already exists, unless --force):
  c1        Linear MFD: 100 OLS "investors" on the paper's random 76-of-153 characteristics, true target
  b1        Placebo: same linear investors, each trained on returns shuffled within month (learns nothing)
  a1        Point-in-time linear MFD: investors may only use characteristics published (journal year - 3) by then
  a3        Specification curve over design choices that need no refit (144 specs)
  b3        Does MFD line up with real disagreement? (analyst dispersion, turnover, short interest if available)
  b4        Tail events: does MFD flag the stocks that later jump +100% / crash -50%, vs IVOL, MAX, AFD?
  f_base    Forest MFD, paper spec but 200 trees per forest (cost control; reference for the other forests)
  f_noise   Forest placebo: paper spec, 200 trees, trained on within-month shuffled returns
  f_pit     Forest point-in-time: paper spec, 200 trees, published characteristics only
  f_deep    Hyper-parameter perturbation: max_depth 6 (vs 3)
  f_stump   Hyper-parameter perturbation: max_depth 1, 500 trees
  f_sk      Near-default scikit-learn forest: unpruned trees, sqrt features, 50 trees, 50 investors
  report    Summary table + figures (always re-run)

Run from replication_package/:
    .venv\\Scripts\\python.exe programs\\04_hindsight\\run_rest.py              # everything
    .venv\\Scripts\\python.exe programs\\04_hindsight\\run_rest.py --skip-forests
    .venv\\Scripts\\python.exe programs\\04_hindsight\\run_rest.py --only c1 b1
Forests resume block-by-block (12-month refit blocks) after an interruption: just re-run.
"""
import argparse
import ctypes
import platform
import re
import time

import numpy as np
import pandas as pd

from common import (DER, HD, M_FRAC, OUT, PAPER_END, POST_END, ROOT, Bar, append_summary, decile_spread,
                    evaluate, load_main, load_panel, log, nw, winsorize_by_block)

WINDOW, FREQ, SEED = 120, 12, 987654321
_P = None


def panel():
    global _P
    if _P is None:
        print("loading characteristics panel ...")
        _P = load_panel()
        _P["y_w"] = winsorize_by_block(_P["y"], _P["slices"])
    return _P


def keep_awake(on=True):
    if platform.system() == "Windows":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | (0x00000001 if on else 0))


def pub_years(cols):
    """Journal year of each JKP characteristic (Factor Details.xlsx); uncited HXZ/JKP variants -> 2020."""
    fd = pd.read_excel(ROOT / "data" / "raw" / "Factor Details.xlsx").dropna(subset=["abr_jkp"])
    fd["yr"] = fd.cite.astype(str).str.extract(r"(\d{4})")[0].astype(float)
    yr = fd.set_index("abr_jkp").yr.to_dict()
    return np.array([yr.get(c, np.nan) if not np.isnan(yr.get(c, np.nan)) else 2020.0 for c in cols])


def investor_subsets(K, n_inv, rng):
    m = int(round(K * M_FRAC))
    return [np.sort(rng.choice(K, m, replace=False)) for _ in range(n_inv)], [rng.permutation(K) for _ in range(n_inv)]


def pit_subset(order, avail):
    av = [c for c in order if avail[c]]
    return np.sort(np.array(av[: max(int(round(avail.sum() * M_FRAC)), 2)]))


def within_month_perm(lengths, rng):
    ids = np.repeat(np.arange(len(lengths)), lengths)
    return np.lexsort((rng.random(len(ids)), ids))


def save_measure(rows_list, path):
    meas = pd.concat(rows_list, ignore_index=True)
    meas.to_parquet(path)
    return meas


# =========================================================================== linear engine (c1, b1, a1)
def linear_mfd(name, mode, n_inv=100, lam=1e-3):
    P = panel()
    X, yw, sl, dates, K = P["X"], P["y_w"], P["slices"], P["dates"], len(P["cols"])
    rng = np.random.default_rng(SEED)
    subsets, orders = investor_subsets(K, n_inv, rng)
    py = pub_years(P["cols"]) if mode == "pit" else None
    n_months = len(dates) - WINDOW
    blocks = list(range(0, n_months, FREQ))
    bar = Bar(len(blocks), f"{name:<8}")
    out, cover = [], []
    for j, b in enumerate(blocks):
        win = slice(sl[b].start, sl[b + WINDOW - 1].stop)
        Xw = X[win].astype(np.float64)
        y = yw[win]
        n = len(y)
        G = np.empty((K + 1, K + 1))
        G[0, 0], G[0, 1:] = n, Xw.sum(0)
        G[1:, 0] = G[0, 1:]
        G[1:, 1:] = Xw.T @ Xw
        reg = lam * n * np.eye(K + 1)
        reg[0, 0] = 0
        fit_year = dates[b + WINDOW].year
        if mode == "pit":
            avail = (py - 3) < fit_year
            cover.append(dict(year=fit_year, n_available=int(avail.sum())))
            if avail.sum() < 4:
                bar.show(j + 1, f"| {fit_year}: {avail.sum()} chars known, skipped")
                continue
        brng = np.random.default_rng(SEED + b)
        lengths = [sl[t].stop - sl[t].start for t in range(b, b + WINDOW)]
        c_true = np.concatenate([[y.sum()], Xw.T @ y])
        B = np.zeros((K + 1, n_inv))
        for k in range(n_inv):
            S = pit_subset(orders[k], avail) if mode == "pit" else subsets[k]
            idx = np.concatenate([[0], S + 1])
            if mode == "noise":
                yk = y[within_month_perm(lengths, brng)]
                c = np.concatenate([[yk.sum()], Xw.T @ yk])
            else:
                c = c_true
            B[idx, k] = np.linalg.solve(G[np.ix_(idx, idx)] + reg[np.ix_(idx, idx)], c[idx])
        for t in range(b + WINDOW, min(b + WINDOW + FREQ, len(dates))):
            F = X[sl[t]].astype(np.float64) @ B[1:] + B[0]
            out.append(pd.DataFrame({"date": dates[t], "permno": P["permno"][sl[t]],
                                     "value": F.std(axis=1, ddof=1), "mean": F.mean(axis=1)}))
        bar.show(j + 1, f"| fit {fit_year}")
    bar.close()
    meas = save_measure(out, HD / f"measure_{name}.pq")
    if cover:
        pd.DataFrame(cover).to_csv(OUT / f"{name}_coverage.csv", index=False)
    return meas


# =========================================================================== forest engine
def forest_mfd(name, params, mode="true", n_inv=100):
    try:
        from sklearnex import patch_sklearn
        patch_sklearn(verbose=False)
    except Exception:
        pass
    from sklearn.ensemble import RandomForestRegressor

    P = panel()
    X, yw, sl, dates, K = P["X"], P["y_w"], P["slices"], P["dates"], len(P["cols"])
    rng = np.random.default_rng(SEED)
    subsets, orders = investor_subsets(K, n_inv, rng)
    py = pub_years(P["cols"]) if mode == "pit" else None
    ck = HD / f"forest_{name}"
    ck.mkdir(exist_ok=True)
    n_months = len(dates) - WINDOW
    blocks = list(range(0, n_months, FREQ))
    done = sum((ck / f"block_{b:04d}.pq").exists() for b in blocks)
    bar = Bar(len(blocks), f"{name:<8}")
    bar.show(done, "| resuming" if done else "")
    t_start, n_new = time.time(), 0
    for j, b in enumerate(blocks):
        f = ck / f"block_{b:04d}.pq"
        if f.exists():
            continue
        win = slice(sl[b].start, sl[b + WINDOW - 1].stop)
        Xw, y = X[win], yw[win]
        fit_year = dates[b + WINDOW].year
        if mode == "pit":
            avail = (py - 3) < fit_year
            if avail.sum() < 4:
                pd.DataFrame(columns=["date", "permno", "value", "mean"]).to_parquet(f)
                continue
        brng = np.random.default_rng(SEED + b)
        lengths = [sl[t].stop - sl[t].start for t in range(b, b + WINDOW)]
        pred_t = list(range(b + WINDOW, min(b + WINDOW + FREQ, len(dates))))
        Xp = [X[sl[t]] for t in pred_t]
        F = [np.empty((len(x), n_inv), np.float32) for x in Xp]
        for k in range(n_inv):
            S = pit_subset(orders[k], avail) if mode == "pit" else subsets[k]
            yk = y[within_month_perm(lengths, brng)] if mode == "noise" else y
            rf = RandomForestRegressor(n_jobs=-1, random_state=int(SEED % 100000 + 131 * b + k), **params)
            rf.fit(Xw[:, S], yk)
            for i, x in enumerate(Xp):
                F[i][:, k] = rf.predict(x[:, S])
            if k % 5 == 4:
                bar.show(done, f"| block fit {fit_year}: investor {k+1}/{n_inv}")
        pd.concat([pd.DataFrame({"date": dates[t], "permno": P["permno"][sl[t]], "value": Fi.std(axis=1, ddof=1),
                                 "mean": Fi.mean(axis=1)}) for t, Fi in zip(pred_t, F)]).to_parquet(f)
        done += 1
        n_new += 1
        bar.show(done, f"| finished {fit_year}")
        if done % 5 == 0:
            log(f"{name}: {done}/{len(blocks)} blocks")
    bar.close()
    return save_measure([pd.read_parquet(ck / f"block_{b:04d}.pq") for b in blocks], HD / f"measure_{name}.pq")


FORESTS = {
    "f_base": ("Forest, paper spec, 200 trees", dict(max_depth=3, n_estimators=200, max_features=0.05, max_samples=0.05, min_samples_split=5), "true", 100),
    "f_noise": ("Forest placebo: trained on shuffled returns", dict(max_depth=3, n_estimators=200, max_features=0.05, max_samples=0.05, min_samples_split=5), "noise", 100),
    "f_pit": ("Forest, published characteristics only", dict(max_depth=3, n_estimators=200, max_features=0.05, max_samples=0.05, min_samples_split=5), "pit", 100),
    "f_deep": ("Forest, max_depth 6", dict(max_depth=6, n_estimators=200, max_features=0.05, max_samples=0.05, min_samples_split=5), "true", 100),
    "f_stump": ("Forest, max_depth 1 (stumps)", dict(max_depth=1, n_estimators=500, max_features=0.05, max_samples=0.05, min_samples_split=5), "true", 100),
    "f_sk": ("Forest, near-default sklearn (unpruned)", dict(max_depth=None, n_estimators=50, max_features="sqrt", max_samples=0.05, min_samples_split=2), "true", 50),
}
LINEAR = {"c1": ("Linear MFD (OLS investors)", "true"),
          "b1": ("Linear placebo: trained on shuffled returns", "noise"),
          "a1": ("Linear MFD, published characteristics only", "pit")}


# =========================================================================== a3 specification curve
def exchcd():
    p = DER / "exchcd.pq"
    if not p.exists():
        parts, i = [], 0
        bar = Bar(5, "reading exchange codes from usa.csv (one-off)")
        for c in pd.read_csv(ROOT / "data" / "raw" / "usa.csv", usecols=["permno", "date", "crsp_exchcd"], chunksize=1_000_000):
            parts.append(c[c.date >= 19760731])
            i += 1
            bar.total = max(bar.total, i + 1)
            bar.show(i, "chunks")
        bar.close()
        pd.concat(parts).to_parquet(p)
    e = pd.read_parquet(p)
    e["date"] = pd.to_datetime(e.date.astype(str), format="%Y%m%d") + pd.offsets.MonthEnd(0)
    return e.drop_duplicates(["date", "permno"])


def task_a3():
    main = load_main()
    main = main[main.date <= PAPER_END]
    ex = exchcd()
    sz = pd.read_parquet(DER / "size_grp.pq")
    sz["date"] = pd.to_datetime(sz.date.astype(str), format="%Y%m%d") + pd.offsets.MonthEnd(0)
    pr = pd.read_parquet(DER / "JKP_chars.pq", columns=["prc"]).reset_index()
    pr["date"] = pd.to_datetime(pr.date.astype(str), format="%Y%m%d") + pd.offsets.MonthEnd(0)
    r = pd.read_parquet(DER / "RET.pq").reset_index()
    r["date"] = pd.to_datetime(r.date.astype(str), format="%Y%m%d") + pd.offsets.MonthEnd(0)
    r = r.sort_values(["permno", "date"])
    for h in (2, 3):
        nxt = r.groupby("permno").ret_exc_lead1m.shift(-(h - 1))
        gap = (r.groupby("permno").date.shift(-(h - 1)) - r.date).dt.days
        r[f"lead{h}"] = np.where((gap > 25 * (h - 1)) & (gap < 35 * (h - 1)), nxt, np.nan)
    r["ret3"] = r[["ret_exc_lead1m", "lead2", "lead3"]].mean(axis=1, skipna=False) * 100
    d = (main.merge(ex, on=["date", "permno"], how="left").merge(sz.drop_duplicates(["date", "permno"]), on=["date", "permno"], how="left")
         .merge(pr, on=["date", "permno"], how="left").merge(r[["date", "permno", "ret3"]], on=["date", "permno"], how="left"))
    universes = {"all stocks": d.index == d.index, "price > $10": d.prc.abs() > 10,
                 "ex-microcaps": ~d.size_grp.isin(["micro", "nano"])}
    combos = [(bp, n, u) for bp in ["all", "NYSE"] for n in [5, 10] for u in universes]
    bar = Bar(len(combos), "a3 spec curve")
    rows = []
    for j, (bp, n, u) in enumerate(combos):
        x = d[universes[u]].copy()
        if bp == "all":
            x["q"] = x.groupby("date").mfd.transform(lambda s: np.ceil(s.rank(method="first") / len(s) * n))
        else:
            def assign(g):
                ny = g.loc[g.crsp_exchcd == 1, "mfd"]
                if len(ny) < 3 * n:
                    return pd.Series(np.nan, index=g.index)
                th = np.quantile(ny, np.arange(1, n) / n)
                return pd.Series(np.searchsorted(th, g.mfd.values, side="right") + 1, index=g.index, dtype=float)
            x["q"] = x.groupby("date", group_keys=False)[["mfd", "crsp_exchcd"]].apply(assign)
        for hold, col in [(1, "ret"), (3, "ret3")]:
            for w in ["ew", "vw"]:
                y = x.dropna(subset=["q", col])
                if w == "ew":
                    pr_ = y.groupby(["date", "q"])[col].mean().unstack()
                else:
                    y = y.assign(rw=y[col] * y.me)
                    g = y.groupby(["date", "q"])
                    pr_ = (g.rw.sum() / g.me.sum()).unstack()
                s = pr_[1.0] - pr_[float(n)]
                for start in ["1976", "1985", "1995"]:
                    a = s[s.index >= start]
                    m, t = nw(a.values)
                    m3, t3 = nw(s[s.index >= "2003-01-01"].values)
                    rows.append(dict(breakpoints=bp, quantiles=n, universe=u, holding=hold, weighting=w.upper(),
                                     start=start, mean=m, t=t, mean_2003=m3, t_2003=t3,
                                     paper_spec=(bp == "all" and n == 10 and u == "all stocks" and hold == 1 and start == "1976")))
        bar.show(j + 1, f"| {bp}, {n}-tiles, {u}")
    bar.close()
    sc = pd.DataFrame(rows)
    sc.to_csv(OUT / "a3_spec_curve.csv", index=False)
    for w in ["EW", "VW"]:
        z = sc[sc.weighting == w]
        print(f"  {w}: {len(z)} specs | t>1.96 in {np.mean(z.t > 1.96):.0%} (full) and {np.mean(z.t_2003 > 1.96):.0%} (2003+ only) "
              f"| median t {z.t.median():.2f} / {z.t_2003.median():.2f}")


# =========================================================================== b3 real disagreement
def task_b3():
    main = load_main()
    main = main[main.date <= PAPER_END]
    g = pd.read_csv(ROOT / "data" / "raw" / "green.csv")
    g["date"] = pd.to_datetime(g.DATE.astype(str), format="%Y%m%d") + pd.offsets.MonthEnd(0)
    g = g.dropna(subset=["disp"]).drop_duplicates(["date", "permno"])[["date", "permno", "disp", "numest"]]
    ch = pd.read_parquet(DER / "JKP_chars.pq", columns=["ivol_capm_21d", "turnover_126d", "market_equity", "prc"]).reset_index()
    ch["date"] = pd.to_datetime(ch.date.astype(str), format="%Y%m%d") + pd.offsets.MonthEnd(0)
    ext = pd.read_parquet(DER / "char_extremity.pq")
    ext["date"] = pd.to_datetime(ext.date.astype(str), format="%Y%m%d") + pd.offsets.MonthEnd(0)
    d = main.merge(g, on=["date", "permno"], how="left").merge(ch, on=["date", "permno"], how="left").merge(ext, on=["date", "permno"], how="left")
    cols = {"mfd": "MFD", "disp": "AFD (analyst dispersion)", "turnover_126d": "Turnover", "ivol_capm_21d": "IVOL", "extremity": "Char. extremity"}
    si = ROOT / "data" / "raw" / "short_interest.csv"
    if si.exists():
        s = pd.read_csv(si)
        s["date"] = pd.to_datetime(s.date) + pd.offsets.MonthEnd(0)
        s = s.groupby(["date", "permno"]).shortint.last().reset_index()
        d = d.merge(s, on=["date", "permno"], how="left")
        d["sir"] = d.shortint / (d.market_equity * 1e6 / d.prc.abs())
        cols["sir"] = "Short interest ratio"
    else:
        print("  (no data/raw/short_interest.csv: run final/get_short_interest.py to add short interest)")
    keys = list(cols)
    bar = Bar(d.date.nunique(), "b3 correlations")
    mats = []
    for i, (dt, x) in enumerate(d.groupby("date")):
        x = x[keys]
        if x.disp.notna().sum() > 50:
            mats.append(x.rank().corr())
        bar.show(i + 1)
    bar.close()
    C = sum(mats) / len(mats)
    C = C.rename(index=cols, columns=cols)
    C.to_csv(OUT / "b3_spearman_matrix.csv")
    print(C.round(2).to_string())
    # partial correlation MFD ~ AFD | IVOL, extremity  (monthly, ranks)
    pc = []
    for dt, x in d.dropna(subset=["mfd", "disp", "ivol_capm_21d", "extremity"]).groupby("date"):
        if len(x) < 100:
            continue
        Z = np.column_stack([np.ones(len(x)), x.ivol_capm_21d.rank(), x.extremity.rank()])
        res = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
        pc.append(np.corrcoef(res(x.mfd.rank().values), res(x.disp.rank().values))[0, 1])
    print(f"  partial corr(MFD, AFD | IVOL, extremity) = {np.mean(pc):.3f}")
    # horse race inside the analyst-covered sample
    cov = d.dropna(subset=["disp"])
    rows = evaluate(cov[["date", "permno", "mfd"]].rename(columns={"mfd": "value"}), "Real MFD, analyst-covered stocks only", cov.assign(ret=cov.ret))
    rows += evaluate(cov[["date", "permno", "disp"]].rename(columns={"disp": "value"}), "AFD (analyst dispersion), same stocks", cov)
    append_summary(rows)
    pd.DataFrame({"partial_corr_mfd_afd_given_ivol_ext": [np.mean(pc)], "afd_coverage_share": [d.disp.notna().mean()]}).to_csv(OUT / "b3_partial.csv", index=False)


# =========================================================================== b4 tail events
def task_b4():
    main = load_main()
    main = main[main.date <= POST_END]
    ch = pd.read_parquet(DER / "JKP_chars.pq", columns=["ivol_capm_21d", "rmax1_21d"]).reset_index()
    ch["date"] = pd.to_datetime(ch.date.astype(str), format="%Y%m%d") + pd.offsets.MonthEnd(0)
    g = pd.read_csv(ROOT / "data" / "raw" / "green.csv")
    g["date"] = pd.to_datetime(g.DATE.astype(str), format="%Y%m%d") + pd.offsets.MonthEnd(0)
    g = g.dropna(subset=["disp"]).drop_duplicates(["date", "permno"])[["date", "permno", "disp"]]
    d = main.merge(ch, on=["date", "permno"], how="left").merge(g, on=["date", "permno"], how="left")
    for nm, f in [("lin", "measure_c1.pq"), ("rand", "measure_b2_random_s1.pq")]:
        if (HD / f).exists():
            d = d.merge(pd.read_parquet(HD / f, columns=["date", "permno", "value"]).rename(columns={"value": nm}),
                        on=["date", "permno"], how="left")
    meas = {"mfd": "MFD", "ivol_capm_21d": "IVOL", "rmax1_21d": "MAX", "disp": "AFD", "lin": "Linear MFD", "rand": "Random-weight placebo"}
    meas = {k: v for k, v in meas.items() if k in d}
    for k in meas:
        d[k + "_pct"] = d.groupby("date")[k].rank(pct=True)
    rows = []
    for ev, mask in [("next-month return > +100%", d.ret > 100), ("next-month return < -50%", d.ret < -50)]:
        e = d[mask & (d.date <= PAPER_END)]
        for k, v in meas.items():
            p = e[k + "_pct"].dropna()
            rows.append(dict(event=ev, measure=v, n_events=len(p), mean_percentile=p.mean(), share_in_top_decile=(p > 0.9).mean()))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "b4_tail_events.csv", index=False)
    print(t.round(3).to_string(index=False))
    meme = d[d.date.isin([pd.Timestamp("2020-12-31"), pd.Timestamp("2021-01-31")])].nlargest(20, "ret")
    meme = meme[["date", "permno", "ret"] + [k + "_pct" for k in meas]]
    meme.to_csv(OUT / "b4_meme_window_top20.csv", index=False)
    print("\n  Dec 2020 / Jan 2021 formation: 20 largest next-month returns, percentile of each measure")
    print(meme.round(2).to_string(index=False))


# =========================================================================== report
def task_report():
    import matplotlib.pyplot as plt
    import style as S
    S.apply()
    S.FIG_DIR = OUT / "figures"
    S.FIG_DIR.mkdir(exist_ok=True)
    SRC = "Source: our replication of Bali, Kelly, Moerke & Rahman (RFS) with JKP/WRDS data."
    s = pd.read_csv(OUT / "summary_measures.csv")
    # collapse random seeds into one row (mean; min-max kept for the note)
    rs = s[s.measure.str.startswith("Random weights")]
    if len(rs):
        agg = rs.groupby(["weighting", "period"]).agg(mean=("mean", "mean"), t=("t", "mean"), months=("months", "first"),
                                                         sharpe=("sharpe", "mean"), spearman_with_mfd=("spearman_with_mfd", "mean")).reset_index()
        agg["measure"] = "Random weights, no learning (B2, 5-seed avg)"
        s = pd.concat([s[~s.measure.str.startswith("Random weights")], agg], ignore_index=True)
    order = ["Real MFD (paper)", "Forest, paper spec, 200 trees", "Forest, max_depth 6", "Forest, max_depth 1 (stumps)",
             "Forest, near-default sklearn (unpruned)", "Linear MFD (OLS investors)", "Forest, published characteristics only",
             "Linear MFD, published characteristics only", "Forest placebo: trained on shuffled returns",
             "Linear placebo: trained on shuffled returns", "Random weights, no learning (B2, 5-seed avg)",
             "MFD residual after 153 chars + |chars| (C2)"]
    order = [o for o in order if o in set(s.measure)]
    s.to_csv(OUT / "summary_measures_collapsed.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(S.FULL_W, (2.6 + 0.62 * len(order)) * S.CM), sharey=True)
    for ax, w in zip(axes, ["EW", "VW"]):
        y = np.arange(len(order))[::-1]
        for yi, mname in zip(y, order):
            for per, col, dy in [("paper", S.REP, 0.17), ("2003+", S.EXT, -0.17)]:
                r = s[(s.measure == mname) & (s.weighting == w) & (s.period == per)]
                if not len(r):
                    continue
                m, t = r["mean"].iloc[0], r.t.iloc[0]
                se = abs(m / t) if t else np.nan
                ax.plot([m - 1.96 * se, m + 1.96 * se], [yi + dy] * 2, color=col, lw=1.5)
                ax.plot(m, yi + dy, "o", ms=5, color=col, mfc=col if abs(t) >= 1.96 else "white", mew=1.4)
        ax.axvline(0, color="#9e9e9e", lw=0.9)
        ax.set_yticks(y, order)
        ax.grid(axis="y", visible=False)
        ax.set_title("Equal-weighted" if w == "EW" else "Value-weighted")
        ax.set_xlabel("Low − High spread (% / month)")
    axes[1].plot([], [], "o-", color=S.REP, label="1976–2022")
    axes[1].plot([], [], "o-", color=S.EXT, label="2003–2022")
    axes[1].plot([], [], "o", color="#757575", mfc="white", ls="none", label="hollow = n.s.")
    axes[1].legend(loc="lower right", fontsize=7)
    S.header(fig, "Does learning matter? MFD against placebos and alternative builds",
             "Decile Low − High spread for each disagreement measure, 95% Newey-West intervals")
    S.footer(fig, "Notes: placebos are trained on returns shuffled within month or use random weights; “published only” restricts "
                  "each investor to characteristics whose journal year minus 3 precedes the forecast year. " + SRC)
    S.save(fig, "hs_measures")

    if (OUT / "a3_spec_curve.csv").exists():
        sc = pd.read_csv(OUT / "a3_spec_curve.csv")
        fig, axes = plt.subplots(1, 2, figsize=(S.FULL_W, 6.5 * S.CM), sharey=True)
        for ax, (col, ttl) in zip(axes, [("t", "Sample from start year to 2022:11"), ("t_2003", "2003–2022:11 only")]):
            for w, c in [("EW", S.REP), ("VW", S.INK)]:
                z = sc[sc.weighting == w].sort_values(col).reset_index(drop=True)
                ax.plot(np.arange(len(z)), z[col], "o", ms=2.8, color=c, label=w)
                ps = z[z.paper_spec]
                ax.plot(ps.index, ps[col], "D", ms=6, mfc="white", mec=S.EXT, mew=1.6)
            ax.axhspan(-1.96, 1.96, color="#f2f2f2", lw=0)
            ax.set_title(ttl)
            ax.set_xlabel("Specification (sorted by t)")
        axes[0].set_ylabel("Newey-West t of Low − High")
        axes[0].legend(loc="upper left")
        axes[1].text(0.98, 0.04, "open diamond = paper’s specification", transform=axes[1].transAxes, ha="right", fontsize=7, color=S.INK_2)
        S.header(fig, "Specification curve: 72 design choices per weighting",
                 "Breakpoints (all / NYSE) × quintiles / deciles × universe (all, price > $10, ex-microcaps) × holding (1 / 3 months) × start (1976 / 85 / 95)")
        S.footer(fig, SRC)
        S.save(fig, "hs_spec_curve")

    if (OUT / "b4_tail_events.csv").exists() and (OUT / "c2_r2.csv").exists():
        r2 = pd.read_csv(OUT / "c2_r2.csv", index_col=0)
        b4 = pd.read_csv(OUT / "b4_tail_events.csv")
        fig, axes = plt.subplots(1, 2, figsize=(S.FULL_W, 6.5 * S.CM), gridspec_kw={"width_ratios": [1, 1.1], "wspace": 0.9})
        ax = axes[0]
        v = r2["paper sample"]
        ax.barh(np.arange(len(v))[::-1], v.values * 100, color=S.REP, height=0.6)
        for i, x in zip(np.arange(len(v))[::-1], v.values):
            ax.text(x * 100 + 1.5, i, f"{x:.0%}", va="center", fontsize=7.5, color=S.INK)
        ax.set_yticks(np.arange(len(v))[::-1], v.index)
        ax.set_xlim(0, 100); ax.grid(axis="y", visible=False)
        ax.set_xlabel("Avg. monthly R² of rank(MFD), %")
        ax.set_title("MFD is mostly a function of known characteristics")
        ax = axes[1]
        e = b4[b4.event.str.contains("100")].set_index("measure")
        ax.barh(np.arange(len(e))[::-1], e.share_in_top_decile * 100, color=[S.EXT if m == "MFD" else "#9e9e9e" for m in e.index], height=0.6)
        for i, x in zip(np.arange(len(e))[::-1], e.share_in_top_decile):
            ax.text(x * 100 + 1.5, i, f"{x:.0%}", va="center", fontsize=7.5, color=S.INK)
        ax.axvline(10, color=S.INK, lw=0.8, ls=(0, (2, 2)))
        ax.set_yticks(np.arange(len(e))[::-1], e.index)
        ax.set_xlim(0, 100); ax.grid(axis="y", visible=False)
        ax.set_xlabel("% of +100% months flagged in top decile")
        ax.set_title("Who saw the jumps coming?")
        S.header(fig, "MFD is mostly known characteristics, and no better than IVOL at flagging jumps",
                 "Left: cross-sectional R² of rank(MFD). Right: share of next-month +100% stock-months that each measure ranked in its top decile")
        S.footer(fig, "Notes: dashed line = 10%, what a random ranking would flag. " + SRC)
        S.save(fig, "hs_r2_tail")
    print("report written to", OUT)


# =========================================================================== main
TASKS = ["c1", "b1", "a1", "a3", "b3", "b4"] + list(FORESTS) + ["report"]


def done_already(t):
    if t in LINEAR or t in FORESTS:
        return (HD / f"measure_{t}.pq").exists()
    return {"a3": OUT / "a3_spec_curve.csv", "b3": OUT / "b3_spearman_matrix.csv", "b4": OUT / "b4_tail_events.csv"}.get(t, None) is not None and \
        {"a3": OUT / "a3_spec_curve.csv", "b3": OUT / "b3_spearman_matrix.csv", "b4": OUT / "b4_tail_events.csv"}[t].exists()


def run(t):
    if t in LINEAR:
        label, mode = LINEAR[t]
        meas = linear_mfd(t, mode)
        append_summary(evaluate(meas, label))
    elif t in FORESTS:
        label, params, mode, n_inv = FORESTS[t]
        meas = forest_mfd(t, params, mode, n_inv)
        append_summary(evaluate(meas, label))
    else:
        {"a3": task_a3, "b3": task_b3, "b4": task_b4, "report": task_report}[t]()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--skip-forests", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    todo = a.only or [t for t in TASKS if not (a.skip_forests and t in FORESTS)]
    if "report" not in todo:
        todo.append("report")
    keep_awake(True)
    try:
        for i, t in enumerate(todo):
            head = f"=== [{i+1}/{len(todo)}] {t}"
            if t != "report" and not a.force and done_already(t):
                print(head, "- already done, skipping (use --force to redo)")
                continue
            print(head)
            t0 = time.time()
            log(f"start {t}")
            run(t)
            log(f"done {t} in {time.time()-t0:.0f}s")
            print(f"    {t} finished in {time.time()-t0:.0f}s")
    finally:
        keep_awake(False)
