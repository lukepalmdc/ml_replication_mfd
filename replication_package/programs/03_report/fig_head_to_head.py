"""Head-to-head figures: published paper vs. our replication.

Inputs
  results/tab*.tex                       authors' published tables
  results/replication/...                our replication outputs
  data/digitized/paper_fig1_aggregate_mfd.csv   paper's Figure 1 MFD line, read from the vector PDF
  data/derived/mfd_decile_returns.csv    monthly decile returns (build_series.py)
Outputs: results/replication/figures/h2h_*.{pdf,png}
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

ROOT = S.ROOT
RES = ROOT / "results"
REP = RES / "replication"
S.apply()

PAPER_END = pd.Timestamp("2022-11-30")
ROWS = ["Low", "2", "3", "4", "5", "6", "7", "8", "9", "High", "H-L"]
MODELS = ["Excess Return", "CAPM", "FF6", "HXZ", "SY", "DHS"]
SOURCE = ("Source: Bali, Kelly, Moerke & Rahman, “Machine Forecast Disagreement” (RFS), "
          "replication package; our replication using JKP/WRDS data.")


# ---------------------------------------------------------------- parsing
def parse_tab3(path):
    txt = Path(path).read_text().replace("{-}", "-")
    out, cur = {}, None
    for line in txt.splitlines():
        if "Panel A" in line:
            cur = "ew"; out[cur] = {}
        elif "Panel B" in line:
            cur = "vw"; out[cur] = {}
        m = re.match(r"^(Low|\d|High|H-L)&(.*)\\\\", line.strip())
        if m and cur:
            nums = [float(x) for x in re.findall(r"-?\d+\.\d+", m.group(2))]
            out[cur][m.group(1)] = nums
    cols = [c for m in MODELS for c in (m, "t_" + m)]
    return {k: pd.DataFrame(v, index=cols).T for k, v in out.items()}


def parse_simple(path, n=None):
    """Rows of a pylatex tabular -> {label: [numbers]} (numbers in parentheses kept)."""
    rows = {}
    for line in Path(path).read_text().replace("{-}", "-").splitlines():
        if "&" not in line or "Mean" in line or line.startswith("&Low"):
            continue
        parts = line.rstrip("\\%").split("&")
        lab = re.sub(r"\\textrm|\\times|[\$\\{}]|\^", "", parts[0]).strip()
        lab = re.sub(r"\s*\(.*", "", lab).replace("RET_t+1", "RET").strip()
        nums = [float(x) for x in re.findall(r"-?\d+\.\d+", "&".join(parts[1:]))]
        if nums:
            rows[lab] = nums[:n] if n else nums
    return rows


# ---------------------------------------------------------------- figure 1: decile returns
def fig_deciles():
    paper = parse_tab3(RES / "tab3.tex")
    fig, axes = plt.subplots(1, 2, figsize=(S.FULL_W, 7 * S.CM), sharey=True)
    for ax, w, title in zip(axes, ["ew", "vw"], ["Equal-weighted", "Value-weighted"]):
        ours = pd.read_csv(REP / f"tab3_paper_{w}.csv", index_col=0)
        x = np.arange(10)
        p = paper[w].loc[ROWS[:10], "Excess Return"].values
        o = ours.loc[ROWS[:10], "Excess Return"].values
        se = np.abs(o / ours.loc[ROWS[:10], "t_Excess Return"].values)
        ax.axhline(0, color="#bdbdbd", lw=0.8, zorder=1)
        ax.errorbar(x + 0.12, o, yerr=1.96 * se, fmt="o", ms=5, color=S.REP, ecolor=S.REP,
                    elinewidth=1.2, capsize=0, zorder=3, label="Replication (95% CI)")
        ax.plot(x - 0.12, p, "o", ms=5.5, mfc="white", mec=S.PAPER, mew=1.3, zorder=4, label="Paper")
        ax.set_xticks(x, ["Low"] + [str(i) for i in range(2, 10)] + ["High"])
        ax.set_title(title)
        ax.set_xlabel("MFD decile")
        hp, ho = paper[w].loc["H-L"], ours.loc["H-L"]
        ax.text(0.98, 0.96,
                f"High − Low\npaper  {hp['Excess Return']:+.2f}  (t {hp['t_Excess Return']:.2f})\n"
                f"ours   {ho['Excess Return']:+.2f}  (t {ho['t_Excess Return']:.2f})",
                transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=S.INK,
                family="Cascadia Mono", linespacing=1.5, zorder=6,
                bbox=dict(boxstyle="square,pad=0.4", fc="white", ec="#e0e0e0", lw=0.6))
    axes[0].set_ylabel("Avg. monthly excess return, t+1 (%)")
    axes[0].legend(loc="lower left")
    S.header(fig, "MFD decile returns: paper vs. replication",
             "Monthly excess returns of decile portfolios sorted on machine forecast disagreement, "
             "1976:08–2022:11 formation months")
    S.footer(fig, "Notes: whiskers are 95% intervals from Newey-West (6 lags) t-statistics. " + SOURCE)
    S.save(fig, "h2h_decile_returns")


# ---------------------------------------------------------------- figure 2: alphas forest plot
def fig_alphas():
    paper = parse_tab3(RES / "tab3.tex")
    fig, axes = plt.subplots(1, 2, figsize=(S.FULL_W, 7.2 * S.CM), sharex=True)
    y = np.arange(len(MODELS))[::-1]
    labels = ["Raw excess", "CAPM α", "FF6 α", "HXZ q5 α", "Stambaugh-Yuan α", "DHS α"]
    for ax, w, title in zip(axes, ["ew", "vw"], ["Equal-weighted H−L", "Value-weighted H−L"]):
        ours = pd.read_csv(REP / f"tab3_paper_{w}.csv", index_col=0).loc["H-L"]
        pp = paper[w].loc["H-L"]
        for off, src, color, hollow in [(0.15, pp, S.PAPER, True), (-0.15, ours, S.REP, False)]:
            est = np.array([src[m] for m in MODELS])
            se = np.abs(est / np.array([src["t_" + m] for m in MODELS]))
            ax.hlines(y + off, est - 1.96 * se, est + 1.96 * se, color=color, lw=1.4, zorder=2)
            ax.plot(est, y + off, "o", ms=5.5, mfc="white" if hollow else color, mec=color,
                    mew=1.3, zorder=3)
        ax.axvline(0, color="#9e9e9e", lw=0.9, zorder=1)
        ax.set_yticks(y, labels if ax is axes[0] else [])
        ax.grid(axis="x"); ax.grid(axis="y", visible=False)
        ax.set_title(title)
        ax.set_xlabel("% per month")
    handles = [Line2D([], [], marker="o", ls="-", color=S.PAPER, mfc="white", mew=1.3, label="Paper"),
               Line2D([], [], marker="o", ls="-", color=S.REP, label="Replication")]
    axes[0].legend(handles=handles, loc="upper right")
    S.header(fig, "The high-minus-low MFD spread survives every factor model, paper and replication alike",
             "Point estimates with 95% Newey-West intervals; paper sample 1976:08–2022:11")
    S.footer(fig, "Notes: SY and DHS series end 2016:12 and 2018:12, so those alphas use the overlapping months only. " + SOURCE)
    S.save(fig, "h2h_alphas")


# ---------------------------------------------------------------- figure 3: every table cell
def fig_tables():
    specs = [
        ("tab1", "Table 1 · summary stats", None),
        ("tab2", "Table 2 · correlations with MFD", None),
        ("tab4", "Table 4 · decile characteristics", 11),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(S.FULL_W, 6.4 * S.CM), gridspec_kw={"wspace": 0.38})
    for ax, (tab, title, n) in zip(axes, specs):
        P = parse_simple(RES / f"{tab}.tex", n)
        O = parse_simple(REP / "paper_sample" / f"{tab}.tex", n)
        xs, ys = [], []
        for k in P:
            if k in O and len(P[k]) == len(O[k]):
                xs += P[k]; ys += O[k]
        xs, ys = np.array(xs), np.array(ys)
        lo, hi = min(xs.min(), ys.min()), max(xs.max(), ys.max())
        pad = 0.05 * (hi - lo)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="#bdbdbd", lw=0.9, zorder=1)
        ax.plot(xs, ys, "o", ms=3.6, color=S.REP, alpha=0.75, mec="white", mew=0.4, zorder=2)
        ax.set_xlim(lo - pad, hi + pad); ax.set_ylim(lo - pad, hi + pad)
        ax.set_aspect("equal")
        ax.grid(axis="both")
        ax.set_title(title, fontsize=8.3)
        ax.set_xlabel("Paper")
        corr = np.corrcoef(xs, ys)[0, 1]
        mad = np.median(np.abs(xs - ys))
        ax.text(0.97, 0.04, f"{len(xs)} cells\nρ = {corr:.3f}\nmed |Δ| {mad:.2f}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5, color=S.INK,
                family="Cascadia Mono", linespacing=1.5)
    axes[0].set_ylabel("Replication")
    S.header(fig, "Every reported cell, paper vs. replication",
             "Each dot is one number in the published table; the grey line is a perfect match")
    S.footer(fig, SOURCE)
    S.save(fig, "h2h_table_cells")


# ---------------------------------------------------------------- figure 4: aggregate MFD through time
def fig_aggregate():
    paper = pd.read_csv(ROOT / "data" / "digitized" / "paper_fig1_aggregate_mfd.csv", parse_dates=["date"])
    m = pd.read_parquet(ROOT / "data" / "mfd" / "main_data.pq").dropna(subset=["mfd"])
    vw = m.groupby("date").apply(lambda x: np.sum(x.mfd * x.me) / x.me.sum())
    ours = (vw.rolling(12).mean() * 12).dropna()
    fig, ax = plt.subplots(figsize=(S.FULL_W, 6.6 * S.CM))
    ins, oos = ours[ours.index <= PAPER_END], ours[ours.index >= PAPER_END]
    ax.axvspan(PAPER_END, ours.index.max() + pd.Timedelta(days=60), color="#f5f5f5", zorder=0, lw=0)
    ax.plot(paper.date, paper.aggregate_mfd_paper, color=S.PAPER, lw=2.4, zorder=2, label="Paper (Figure 1)")
    ax.plot(ins.index, ins.values, color=S.REP, lw=1.4, zorder=3, label="Replication")
    ax.plot(oos.index, oos.values, color=S.EXT, lw=1.6, zorder=3, label="Replication, after paper sample")
    # agreement statistics on the overlap
    p = paper.drop_duplicates("date").set_index("date").aggregate_mfd_paper
    j = pd.concat([p, ours.rename("ours")], axis=1, join="inner")
    corr = j.corr().iloc[0, 1]
    ax.text(0.02, 0.05, f"overlap correlation {corr:.3f}\nmean abs. gap       {np.mean(np.abs(j.iloc[:, 0]-j.ours)):.2f}",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=7.5, family="Cascadia Mono",
            color=S.INK, linespacing=1.5)
    ax.text(PAPER_END + pd.Timedelta(days=90), ax.get_ylim()[0] + 0.15, "extension", color=S.EXT,
            fontsize=7.5, ha="left", va="bottom")
    ax.set_ylabel("Aggregate MFD (annualized, %)")
    ax.xaxis.set_major_locator(mdates.YearLocator(5))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="upper right")
    S.header(fig, "Aggregate disagreement: the paper’s Figure 1 line, recovered and re-estimated",
             "Value-weighted cross-sectional MFD, 12-month moving average; paper series read from the vector PDF")
    S.footer(fig, SOURCE)
    S.save(fig, "h2h_aggregate_mfd")


# ---------------------------------------------------------------- figure 5: cumulative L-H
def fig_cumulative():
    d = pd.read_csv(ROOT / "data" / "derived" / "mfd_decile_returns.csv", parse_dates=["date"])
    d = d[d.port == "H-L"].pivot(index="date", columns="weighting", values="ret")
    lh = -d / 100  # long Low, short High: the profitable side
    fig, ax = plt.subplots(figsize=(S.FULL_W, 6.6 * S.CM))
    ax.axvspan(PAPER_END, lh.index.max() + pd.Timedelta(days=60), color="#f5f5f5", zorder=0, lw=0)
    for w, color, name in [("ew", S.REP, "Equal-weighted"), ("vw", S.INK, "Value-weighted")]:
        cum = np.log1p(lh[w]).cumsum()
        ax.plot(cum.index, cum.values, color=color, lw=1.5)
        post = lh[w][lh.index > PAPER_END]
        ax.text(cum.index[-1] + pd.Timedelta(days=60), cum.iloc[-1],
                f"{name}\npost-paper {post.mean()*100:+.2f}%/mo", color=S.INK, fontsize=7.5, va="center")
    ax.set_ylabel("Cumulative log return, Low − High")
    ax.xaxis.set_major_locator(mdates.YearLocator(5))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_xlim(lh.index.min(), lh.index.max() + pd.Timedelta(days=2600))
    ax.set_xticks([pd.Timestamp(f"{y}-01-01") for y in range(1980, 2026, 5)])
    ax.spines["bottom"].set_bounds(mdates.date2num(lh.index.min()),
                                   mdates.date2num(lh.index.max() + pd.Timedelta(days=60)))
    ax.text(PAPER_END + pd.Timedelta(days=45), 0.1, "after\npaper\nsample", color=S.EXT,
            fontsize=7.5, va="bottom")
    S.header(fig, "Long low-disagreement, short high-disagreement: 50 years of returns",
             "Cumulative log excess return of the Low − High MFD decile spread, 1976:09–2025:12")
    S.footer(fig, "Notes: shaded region (2022:12 onward) is outside the published sample. " + SOURCE)
    S.save(fig, "h2h_cumulative_spread")


if __name__ == "__main__":
    fig_deciles()
    fig_alphas()
    fig_tables()
    fig_aggregate()
    fig_cumulative()
