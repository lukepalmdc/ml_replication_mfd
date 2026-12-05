"""Episodes vs months: what the 1999-2002 and 2020-21 episodes contribute to the MFD trade's mean and its risk.
Output: results/replication/figures/taleb_episodes.{pdf,png} and results/replication/evt/episodes.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

S.apply()
ROOT = S.ROOT
d = pd.read_csv(ROOT / "data" / "derived" / "mfd_decile_returns.csv", parse_dates=["date"])
d = d[d.date <= "2022-11-30"]
lh = -d[d.port == "H-L"].pivot(index="date", columns="weighting", values="ret")
EPIS = {"1999–2002": ("1999-01-01", "2002-12-31"), "2020–21": ("2020-01-01", "2021-12-31")}


def nw(x):
    r = sm.OLS(x, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
    return r.params[0], r.tvalues[0]


in_ep = np.zeros(len(lh), bool)
for a, b in EPIS.values():
    in_ep |= (lh.index >= a) & (lh.index <= b)

rows = []
for w in ["ew", "vw"]:
    s = lh[w]
    dev2 = (s - s.mean()) ** 2
    for name, (a, b) in EPIS.items():
        m = (s.index >= a) & (s.index <= b)
        rows.append(dict(weighting=w.upper(), episode=name, share_months=m.mean(), share_profit=s[m].sum() / s.sum(),
                         share_variance=dev2[m].sum() / dev2.sum(), share_4th=((s - s.mean()) ** 4)[m].sum() / ((s - s.mean()) ** 4).sum()))
    mf, tf = nw(s.values)
    me, te = nw(s[~in_ep].values)
    rows.append(dict(weighting=w.upper(), episode="all months", mean=mf, t=tf, sd=s.std()))
    rows.append(dict(weighting=w.upper(), episode="excluding both episodes", mean=me, t=te, sd=s[~in_ep].std()))
tab = pd.DataFrame(rows)
tab.to_csv(ROOT / "results" / "replication" / "evt" / "episodes.csv", index=False)
print(tab.round(3).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(S.FULL_W, 7.0 * S.CM), gridspec_kw={"width_ratios": [1.45, 1], "wspace": 0.6})
ax = axes[0]
s = lh.ew
for name, (a, b) in EPIS.items():
    ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color="#fdeee6", lw=0)
    ax.text(pd.Timestamp(a) - pd.Timedelta(days=120), 5, name, fontsize=7, color=S.EXT, va="bottom", ha="right")
ax.plot(s.index, s.cumsum(), color=S.REP, lw=1.6)
ax.plot(s.index, s.where(~in_ep, 0).cumsum(), color=S.INK, lw=1.3, ls=(0, (3, 2)))
f = tab[(tab.weighting == "EW") & (tab.episode == "all months")].iloc[0]
e = tab[(tab.weighting == "EW") & (tab.episode == "excluding both episodes")].iloc[0]
ax.text(s.index[-1] + pd.Timedelta(days=150), s.cumsum().iloc[-1], f"All months\n{f['mean']:.2f}%/mo, t {f.t:.1f}",
        fontsize=7.2, va="center", color=S.INK)
ax.text(s.index[-1] + pd.Timedelta(days=150), s.where(~in_ep, 0).cumsum().iloc[-1] - 15,
        f"Episodes removed\n{e['mean']:.2f}%/mo, t {e.t:.1f}", fontsize=7.2, va="top", color=S.INK)
ax.set_ylim(-20, 800)
ax.set_xlim(s.index[0], s.index[-1] + pd.Timedelta(days=3600))
ax.xaxis.set_major_locator(mdates.YearLocator(10)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.set_ylabel("Cumulative EW Low − High, % (sum)")
ax.set_title("The mean does not depend on the episodes")

ax = axes[1]
sub = tab[tab.share_months.notna()].reset_index(drop=True)
labels = [f"{r.episode}, {r.weighting}" for r in sub.itertuples()]
y = np.arange(len(sub))[::-1] * 1.0
h = 0.18
for j, (col, clr, lab) in enumerate([("share_months", "#bdbdbd", "months"), ("share_profit", S.REP, "profit"),
                                     ("share_variance", S.EXT, "variance"), ("share_4th", "#8a3a10", "4th moment")]):
    ax.barh(y + (1.5 - j) * h, sub[col] * 100, height=h, color=clr, label=lab)
    for yi, v in zip(y + (1.5 - j) * h, sub[col]):
        ax.text(v * 100 + 1, yi, f"{v:.0%}", va="center", fontsize=6.6, color=S.INK)
ax.set_yticks(y, labels)
ax.grid(axis="y", visible=False)
ax.set_xlim(0, 105)
ax.set_xlabel("Share of the sample total, %")
ax.legend(loc="lower right", fontsize=7, ncol=1, handlelength=1.0, frameon=False)
ax.set_title("… but the risk does")
S.header(fig, "The episodes carry the risk, not the return",
         "Removing 1999–2002 and 2020–21 leaves the EW premium intact; 1999–2002 is 9% of months, 12% of EW profit, 50% of the variance and 88% of the 4th moment")
S.footer(fig, "Notes: shares of the sum of returns (profit), of squared deviations from the mean (variance), of 4th powers (4th moment) and of the number of months, paper sample "
              "1976:08–2022:11. Every estimate of the trade’s tail (worst month, ES, ruin leverage, kurtosis) is anchored on these few episodes. "
              "Source: our replication of Bali, Kelly, Moerke & Rahman (RFS).")
S.save(fig, "taleb_episodes")
