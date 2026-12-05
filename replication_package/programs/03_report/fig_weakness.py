"""Figures for the three most damaging stress-test results (inputs: results/replication/weakness/*.csv)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

S.apply()
W = S.ROOT / "results" / "replication" / "weakness"
SRC = "Source: our replication of Bali, Kelly, Moerke & Rahman (RFS) with JKP/WRDS data, formation months 1976:08–2022:11."
FULL, POST = S.REP, S.EXT

# ------------------------------------------------------------------ F1 attrition forest
s = pd.read_csv(W / "w_sorts_summary.csv")
c = pd.read_csv(W / "w5_costs.csv")
ROWS = [("MFD deciles, {w} (baseline)", "Paper’s decile sort"),
        ("MFD Q1-Q5 within IVOL quintiles, {w}", "Within IVOL quintiles"),
        ("MFD Q1-Q5 within MAX quintiles, {w}", "Within MAX quintiles"),
        ("MFD deciles ex-microcaps, {w}", "Excluding microcaps"),
        ("Residual MFD (net of |forecast|, extremity, IVOL), {w}", "Residual MFD¹"),
        ("COST", "Net of trading costs²")]
fig, axes = plt.subplots(1, 2, figsize=(S.FULL_W, 8.2 * S.CM), sharey=True)
for ax, w in zip(axes, ["EW", "VW"]):
    y = np.arange(len(ROWS))[::-1]
    for yi, (key, lab) in zip(y, ROWS):
        if key == "COST":
            f = c[(c.weighting == w) & (c.period == "full")].iloc[0]; p = c[(c.weighting == w) & (c.period == "2003+")].iloc[0]
            vals = [(f.net, f.t_net), (p.net, p.t_net)]
        else:
            r = s[s.test == key.format(w=w)].iloc[0]
            vals = [(r["mean"], r.t), (r.mean_2003, r.t_2003)]
        for (m, t), col, dy in zip(vals, [FULL, POST], [0.17, -0.17]):
            se = abs(m / t) if t else np.nan
            sig = abs(t) >= 1.96
            ax.plot([m - 1.96 * se, m + 1.96 * se], [yi + dy] * 2, color=col, lw=1.6, solid_capstyle="round")
            ax.plot(m, yi + dy, "o", ms=6, color=col, mfc=col if sig else "white", mew=1.5)
    ax.axvline(0, color="#9e9e9e", lw=0.9)
    ax.set_yticks(y, [lab for _, lab in ROWS])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Low − High MFD spread (% / month)")
    ax.set_title("Equal-weighted" if w == "EW" else "Value-weighted")
    ax.set_xlim(-1.4, 2.0)
axes[1].plot([], [], "o-", color=FULL, label="1976–2022 (paper sample)")
axes[1].plot([], [], "o-", color=POST, label="2003–2022 only")
axes[1].plot([], [], "o", color="#757575", mfc="white", mew=1.5, ls="none", label="hollow = not significant at 5%")
axes[1].legend(loc="lower right", fontsize=7, bbox_to_anchor=(1.0, 1.06), ncol=3, frameon=False, borderaxespad=0, handletextpad=0.4, columnspacing=1.0)
axes[1].set_ylim(-0.6, len(ROWS) - 0.4)
S.header(fig, "Strip out microcaps, mechanics and costs and the premium is gone",
         "Low − High MFD spread with 95% Newey-West intervals under successively harsher tests")
S.footer(fig, "¹ Decile sort on MFD after regressing it (monthly, in ranks) on |mean forecast|, mean |characteristic| and IVOL. "
              "² Monthly turnover of each leg × half the Corwin-Schultz high-low spread; no cost-mitigation rules. "
              "Microcaps = JKP size groups micro and nano (below the NYSE 20th percentile). " + SRC)
S.save(fig, "weak_attrition")

# ------------------------------------------------------------------ F2 costs + legs
g = pd.read_csv(W / "w5_ew_gross_net_series.csv", index_col=0, parse_dates=True)
legs = pd.read_csv(W / "w3_legs.csv")
fig, axes = plt.subplots(1, 2, figsize=(S.FULL_W, 7.0 * S.CM), gridspec_kw={"width_ratios": [1.6, 1], "wspace": 0.3})
ax = axes[0]
for col, clr, lab in [("gross", FULL, "Gross"), ("net", S.INK, "Net of trading costs")]:
    cs = g[col].cumsum()
    ax.plot(cs.index, cs, color=clr, lw=1.6)
    ax.text(cs.index[-1] + pd.Timedelta(days=200), cs.iloc[-1], f"{lab}\n{g[col].mean():.2f}%/mo", fontsize=7.5, va="center", color=S.INK)
ax.axvline(pd.Timestamp("2003-01-01"), color="#bdbdbd", lw=0.9, ls=(0, (2, 2)))
ax.axhline(0, color="#9e9e9e", lw=0.9)
ax.set_ylabel("Cumulative return, % (sum)")
ax.xaxis.set_major_locator(mdates.YearLocator(10)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.set_xlim(g.index[0], g.index[-1] + pd.Timedelta(days=3000))
ax.set_title("EW Low − High: gross vs net")
post = g[g.index >= "2003-01-01"]
ax.text(pd.Timestamp("2004-01-01"), 300,
        f"since 2003: gross {post.gross.mean():.2f}, net {abs(post.net.mean()) if abs(post.net.mean())<0.005 else post.net.mean():.2f}%/mo", fontsize=7.2, color=S.INK_2)
ax = axes[1]
lab = ["Long leg\n(Low − all)", "Short leg\n(all − High)"]
x = np.arange(2)
for i, (per, col, dx) in enumerate([("mean", FULL, -0.2), ("mean_2003", POST, 0.2)]):
    v = legs[legs.weighting == "EW"][per].values
    tcol = "t" if per == "mean" else "t_2003"
    t = legs[legs.weighting == "EW"][tcol].values
    ax.bar(x + dx, v, width=0.38, color=col)
    for xi, vi, ti in zip(x + dx, v, t):
        ax.text(xi, vi + 0.03, f"{vi:.2f}\nt {ti:.1f}", ha="center", va="bottom", fontsize=7, color=S.INK)
ax.set_xticks(x, lab); ax.grid(axis="x", visible=False)
ax.set_ylim(0, 1.25); ax.set_ylabel("% / month")
ax.set_title("Where the EW spread comes from")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=FULL, label="1976–2022"), Patch(color=POST, label="2003–2022")], loc="upper left", fontsize=7)
S.header(fig, "The premium lives in the short leg, and trading costs eat it",
         "Monthly rebalancing turns over ~40% of each leg; costs = turnover × half the Corwin-Schultz spread of the stocks traded")
S.footer(fig, "Notes: 58% of High-MFD stock-months are microcaps vs 35% of Low-MFD. Shorting fees are not included, which would widen the gap. " + SRC)
S.save(fig, "weak_costs_legs")

# ------------------------------------------------------------------ F3 Table 1 under fat tails
tails = pd.read_csv(W / "w6_table1_tails.csv")
tails = tails[tails.variable != "RET (left tail)"].replace({"RET (right tail)": "RET (right tail)"}).sort_values("hill_alpha")
grad = pd.read_csv(W / "w6_risk_gradient.csv", index_col=0)
fig, axes = plt.subplots(1, 2, figsize=(S.FULL_W, 7.0 * S.CM), gridspec_kw={"width_ratios": [1.1, 1], "wspace": 0.35})
ax = axes[0]
y = np.arange(len(tails))
ax.axvspan(0, 2, color="#fdecea", lw=0); ax.axvspan(2, 4, color="#fff4e5", lw=0)
ax.text(1.0, len(tails) - 0.45, "infinite\nvariance", ha="center", va="top", fontsize=7, color=S.INK_2)
ax.text(3.0, len(tails) - 0.45, "infinite\nkurtosis", ha="center", va="top", fontsize=7, color=S.INK_2)
ax.errorbar(tails.hill_alpha, y, xerr=1.96 * tails.se, fmt="o", color=FULL, ms=5, capsize=0, lw=1.4)
for yi, (a, v) in enumerate(zip(tails.hill_alpha, tails.variable)):
    ax.text(a + 0.18, yi, f"{a:.2f}", va="center", fontsize=7.2, color=S.INK)
ax.set_yticks(y, tails.variable); ax.grid(axis="y", visible=False)
ax.set_xlim(0, 7.2); ax.set_ylim(-0.6, len(tails) + 0.4)
ax.set_xlabel("Hill tail index α (top 2%)")
ax.set_title("Table 1 reports an Sd for each of these")
ax = axes[1]
ax.plot(grad.index, grad.var_share_top1pct * 100, "-o", color=FULL, ms=4.5, lw=1.5)
ax.plot(grad.index, grad.mad_share_top1pct * 100, "-o", color=S.INK, ms=4.5, lw=1.5)
ax.text(10.3, grad.var_share_top1pct.iloc[-1] * 100, "share of\nvariance", fontsize=7.2, va="center", color=S.INK)
ax.text(10.3, grad.mad_share_top1pct.iloc[-1] * 100, "share of\nMAD", fontsize=7.2, va="center", color=S.INK)
ax.set_xticks(range(1, 11), ["Low"] + [str(i) for i in range(2, 10)] + ["High"])
ax.set_xlim(0.6, 11.6); ax.set_ylim(0, 40)
ax.set_xlabel("MFD decile"); ax.set_ylabel("% contributed by the top 1% of stock-months")
ax.set_title("1% of observations, up to a third of the variance")
S.header(fig, "Table 1’s standard deviations describe variables that have none",
         "Left: tail index of each Table 1 variable (pooled stock-months). Right: how concentrated each decile’s dispersion is")
S.footer(fig, "Notes: α < 2 means the population variance is infinite, so a reported Sd is a sample artefact that grows with n. "
              "SIZE, ILLIQ and AFD have α ≈ 1.2–1.4. " + SRC)
S.save(fig, "weak_table1_tails")
print("done")
