"""Feature-importance chart: what the forests use to forecast returns vs what drives their disagreement.
Inputs: results/hindsight/importance_forecast.csv, importance_mfd.csv (from feature_importance.py)
Output: results/hindsight/figures/hs_importance.{png,pdf}
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "03_report"))
import style as S  # noqa: E402

S.apply()
ROOT = S.ROOT
H = ROOT / "results" / "hindsight"
S.FIG_DIR = H / "figures"
TOP = 20
GC = {"Momentum": S.REP, "Value": "#0f4d92", "Investment": "#7a9cc6", "Profitability": "#2a9d8f",
      "Intangibles": "#b07cc6", "Trading frictions": S.EXT, "New in JKP": "#e9c46a", "Other": "#bdbdbd"}

a = pd.read_csv(H / "importance_forecast.csv")
b = pd.read_csv(H / "importance_mfd.csv")
r2 = b.test_r2.iloc[0]
NORM = {"value": "Value", "momentum": "Momentum", "investment": "Investment", "profitability": "Profitability",
        "intangibles": "Intangibles", "trading frictions": "Trading frictions", "new": "New in JKP"}
for df in (a, b):
    df["group"] = df.group.fillna("Other").str.strip().str.lower().map(NORM).fillna("Other")


def short(r):
    n = r["name"] if isinstance(r["name"], str) else r["feature"]
    n = n if len(n) <= 38 else n[:36] + "…"
    return f"{n} ({r['feature']})"


fig = plt.figure(figsize=(S.FULL_W * 1.35, 15.5 * S.CM))
gs = fig.add_gridspec(2, 2, height_ratios=[5, 1.05], hspace=0.45, wspace=1.05)
for col, (df, ttl, xl) in enumerate([
        (a, "What the forests use to forecast returns", "Share of impurity importance (avg. 1990, 2000, 2010, 2020 refits)"),
        (b, f"What drives the disagreement (MFD) itself", f"Share of permutation importance (boosted model, test R² = {r2:.2f})")]):
    ax = fig.add_subplot(gs[0, col])
    t = df.sort_values("share", ascending=False).head(TOP).iloc[::-1]
    ax.barh(np.arange(len(t)), t.share * 100, color=[GC.get(g, GC["Other"]) for g in t.group], height=0.72)
    for i, v in enumerate(t.share * 100):
        ax.text(v + 0.15, i, f"{v:.1f}", va="center", fontsize=6.4, color=S.INK)
    ax.set_yticks(np.arange(len(t)), [short(r) for _, r in t.iterrows()], fontsize=6.3)
    ax.set_title(ttl, loc="left", fontsize=8.6)
    ax.set_xlabel(xl, fontsize=7)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, t.share.max() * 100 * 1.18)
    top_share = df.sort_values("share", ascending=False).head(TOP).share.sum()
    ax.text(0.98, 0.02, f"top {TOP} of 153 = {top_share:.0%}", transform=ax.transAxes, ha="right", fontsize=6.8,
            family="Cascadia Mono", color=S.INK)
    # group totals
    gx = fig.add_subplot(gs[1, col])
    g = df.groupby("group").share.sum().sort_values(ascending=False)
    left = 0
    for name, v in g.items():
        gx.barh(0, v * 100, left=left, color=GC.get(name, GC["Other"]), height=0.6, edgecolor="white", lw=1.5)
        if v > 0.06:
            gx.text(left + v * 50, 0, f"{v:.0%}", ha="center", va="center", fontsize=6.6, color="white", fontweight="bold")
        left += v * 100
    gx.set_xlim(0, 100); gx.set_yticks([]); gx.set_xticks([])
    for s in gx.spines.values():
        s.set_visible(False)
    gx.set_title("by characteristic group", loc="left", fontsize=7, color=S.INK_2)
fig.legend(handles=[Patch(color=c, label=k) for k, c in GC.items()], loc="lower center", ncol=8, fontsize=6.8,
           frameon=False, bbox_to_anchor=(0.5, -0.02))
S.header(fig, "The characteristics the forests rely on most are the ones they disagree over",
         "Left: importance inside the 100 forecasting forests (paper spec, 200 trees). Right: which characteristics predict how much "
         "they disagree. Same leaders on both sides: long-lag seasonality, dividend yield, R&D")
S.footer(fig, "Notes: left = mean decrease in impurity of each characteristic, averaged over the investors that see it and over four refit "
              "dates; right = drop in out-of-sample R² when a characteristic is shuffled, for a gradient-boosted model of the monthly MFD "
              "percentile (train/test split by month). Correlated pairs (e.g. annual/non-annual seasonality) share importance; impurity "
              "importance favours continuous features. Groups from the Hou-Xue-Zhang classification in JKP’s Factor Details; "
              "‘Other’ = not classified there. Source: our replication of Bali, Kelly, Moerke & Rahman (RFS) with JKP/WRDS data.",
         y=-0.1)
S.save(fig, "hs_importance")
