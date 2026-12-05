"""Every model specification behind MFD on one chart.

Top block: the authors' own alternatives (Internet Appendix Table E.1, results/ia_tab_e1.tex): 14 random forests,
8 XGBoost and 5 random-Fourier-feature ridge ensembles, plus the paper's main specification (highlighted).
Bottom block: our rebuild (JKP/WRDS data): the 2000-tree replication, tree-depth variants, a point-in-time
characteristic restriction, and the no-learning placebos.
All spreads are shown as Low - High MFD (the profitable trade), % per month, 1976-2022, with 95% Newey-West intervals.
Output: results/replication/figures/param_grid.{png,pdf}, results/replication/evt/param_grid.csv
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

S.apply()
ROOT = S.ROOT
GREY = "#9a9a9a"
FAM_C = {"Random forest": S.REP, "XGBoost": "#0f4d92", "Ridge (random Fourier features)": "#7a9cc6"}


def num(s):
    s = s.replace("{-}", "-").replace("$", "")
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    return float(m.group()) if m else np.nan


def g(v):
    return f"{v:g}" if not np.isnan(v) else ""


def parse_e1():
    rows, panel = [], None
    for line in (ROOT / "results" / "ia_tab_e1.tex").read_text().splitlines():
        if "Panel A" in line:
            panel = "EW"
        elif "Panel B" in line:
            panel = "VW"
        p = line.rstrip("%").rstrip("\\").split("&")
        if len(p) == 21 and p[0] in ("Rf", "Xgbm", "Ridge"):
            rows.append(dict(panel=panel, model=p[0], raw=p, hl=num(p[17]), t=num(p[18])))
    df = pd.DataFrame(rows)
    df["k"] = df.groupby("panel").cumcount()
    out = []
    for k, grp in df.groupby("k"):
        p = grp.raw.iloc[0]
        nf, ni = int(num(p[1])), int(num(p[2]))
        if p[0] == "Rf":
            fam = "Random forest"
            lab = (f"RF  {nf} feat · {ni} inv · depth {int(num(p[5]))} · {int(num(p[6]))} trees · "
                   f"rows {num(p[7]):.1%} · feat/split {num(p[8]):.1%}").replace(".0%", "%")
            paper = (nf, ni, num(p[5]), num(p[6]), num(p[7]), num(p[8])) == (76, 100, 3, 2000, 0.05, 0.05)
        elif p[0] == "Xgbm":
            fam = "XGBoost"
            lab = (f"XGB {nf} feat · {ni} inv · depth {int(num(p[5]))} · {int(num(p[6]))} trees · "
                   f"rows {num(p[7]):.0%} · η {g(num(p[15]))} · λ {g(num(p[14]))}")
            paper = False
        else:
            fam = "Ridge (random Fourier features)"
            gam = re.search(r"e\^\{(-?\d)\}", p[4]); lam = re.search(r"e\^\{(-?\d)\}", p[14])
            lab = (f"Ridge {nf} RFF · {ni} inv · rows {num(p[7]):.0%} · γ e{gam.group(1)} · "
                   f"λ e{lam.group(1)}")
            paper = False
        r = dict(block="Authors (IA Table E.1)", family=fam, label=lab, paper_spec=paper, placebo=False)
        for _, x in grp.iterrows():
            r[f"{x.panel}_mean"], r[f"{x.panel}_t"] = -x.hl, -x.t  # flip to Low - High
        out.append(r)
    return pd.DataFrame(out)


def ours():
    s = pd.read_csv(ROOT / "results" / "hindsight" / "summary_measures_collapsed.csv")
    s = s[s.period == "paper"]
    spec = [("Real MFD (paper)", "Our rebuild: RF 76 feat · 100 inv · depth 3 · 2000 trees (paper spec)", False),
            ("Forest, paper spec, 200 trees", "Our rebuild: same, 200 trees", False),
            ("Forest, max_depth 6", "Our rebuild: depth 6, 200 trees", False),
            ("Forest, max_depth 1 (stumps)", "Our rebuild: depth 1 (stumps), 500 trees", False),
            ("Forest, published characteristics only", "Our rebuild: only characteristics published by then", False),
            ("Linear MFD (OLS investors)", "Our rebuild: linear (OLS) investors", False),
            ("Forest placebo: trained on shuffled returns", "Placebo: forest trained on shuffled returns", True),
            ("Linear placebo: trained on shuffled returns", "Placebo: linear model on shuffled returns", True),
            ("Random weights, no learning (B2, 5-seed avg)", "Placebo: random weights, no training", True)]
    rows = []
    for m, lab, pl in spec:
        r = dict(block="Our rebuild (JKP/WRDS data)", family="Placebo (no learning)" if pl else "Our rebuild",
                 label=lab, paper_spec=False, placebo=pl)
        for w in ["EW", "VW"]:
            x = s[(s.measure == m) & (s.weighting == w)].iloc[0]
            r[f"{w}_mean"], r[f"{w}_t"] = x["mean"], x["t"]
        rows.append(r)
    return pd.DataFrame(rows)


a = parse_e1()
a["fo"] = a.family.map({"Random forest": 0, "XGBoost": 1, "Ridge (random Fourier features)": 2})
a = a.sort_values(["fo", "EW_mean"], ascending=[True, False])
b = ours()
df = pd.concat([a.drop(columns="fo"), b], ignore_index=True)
df.to_csv(ROOT / "results" / "replication" / "evt" / "param_grid.csv", index=False)

# y positions with gaps between families
y, pos, prev = [], 0.0, None
for fam in df.family:
    if prev is not None and fam != prev:
        pos += 0.9
    y.append(pos); pos += 1; prev = fam
df["y"] = -np.array(y)

fig, axes = plt.subplots(1, 2, figsize=(S.FULL_W * 1.35, 21 * S.CM), sharey=True, gridspec_kw={"wspace": 0.08})
fig.subplots_adjust(top=0.95, bottom=0.08)
for ax, w, ttl in zip(axes, ["EW", "VW"], ["Equal-weighted", "Value-weighted"]):
    m, t = df[f"{w}_mean"], df[f"{w}_t"]
    se = (m / t).abs()
    for i, r in df.iterrows():
        c = GREY if r.placebo else (S.EXT if r.block.startswith("Our") else FAM_C[r.family])
        lw = 2.2 if r.paper_spec else 1.1
        ax.plot([m[i] - 1.96 * se[i], m[i] + 1.96 * se[i]], [r.y, r.y], color=c, lw=lw, solid_capstyle="round")
        sig = abs(t[i]) > 1.96
        ax.plot(m[i], r.y, marker="D" if r.paper_spec else "o", ms=6.5 if r.paper_spec else 4.6,
                mfc=c if sig else "white", mec=c, mew=1.3, zorder=3)
    pv = df.loc[df.paper_spec, f"{w}_mean"].iloc[0]
    ax.axvline(pv, color=S.INK, lw=0.8, ls=(0, (2, 2)), zorder=0)
    ax.axvline(0, color=GREY, lw=0.8, zorder=0)
    rng = df[df.block.str.startswith("Auth")][f"{w}_mean"]
    ax.text(1.0, 1.005, f"authors' 27 alternatives: {rng.min():.2f} to {rng.max():.2f}\npaper spec {pv:.2f}, rank "
            f"{int((rng > pv).sum()) + 1} of {len(rng)}", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.4,
            color=S.INK, family="Cascadia Mono")
    ax.set_title(ttl, loc="left")
    ax.set_xlabel("Low − High MFD spread, % per month (95% NW interval)")
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(df.y, df.label, fontsize=6.4)
for tl, r in zip(axes[0].get_yticklabels(), df.itertuples()):
    if r.paper_spec:
        tl.set_fontweight("bold")
    if r.placebo:
        tl.set_color(INK2 := "#6b6b6b")
# family captions
for fam, grp in df.groupby("family", sort=False):
    axes[1].text(1.01, grp.y.max() + 0.2, fam, transform=axes[1].get_yaxis_transform(), fontsize=7.2,
                 color=GREY if fam.startswith("Placebo") else (S.EXT if fam == "Our rebuild" else FAM_C[fam]),
                 fontweight="bold", va="bottom", ha="left")
axes[1].set_xlim(right=axes[1].get_xlim()[1])
hand = [Line2D([], [], marker="D", color=S.REP, lw=2.2, ms=6, label="paper’s main specification"),
        Line2D([], [], marker="o", color=S.INK_2, lw=0, ms=5, label="significant (|t| > 1.96)"),
        Line2D([], [], marker="o", color=S.INK_2, mfc="white", lw=0, ms=5, label="not significant")]
fig.legend(handles=hand, loc="lower center", ncol=3, bbox_to_anchor=(0.55, 0.0), fontsize=7, frameon=False)
S.header(fig, "The model is not the knob: every machine produces the spread, and so does no learning at all",
         "MFD Low − High spread by model specification, 1976–2022. Top: the authors’ 27 alternatives (IA Table E.1). "
         "Bottom: our rebuild, tree variants and placebos")
S.footer(fig, "Notes: authors’ numbers from their Internet Appendix Table E.1 (their data); rebuild and placebos from our JKP/WRDS data, "
              "paper sample. inv = forecasters in the ensemble; feat = characteristics each sees; rows = share of the training sample per "
              "tree; RFF = random Fourier features. Placebos are trained on returns shuffled within month, or use random weights. "
              "Intervals = estimate ± 1.96 × (estimate / t). Source: Bali, Kelly, Moerke & Rahman (RFS) replication package; our replication.",
         y=-0.06)
S.save(fig, "param_grid")
print(df[["family", "label", "EW_mean", "EW_t", "VW_mean", "VW_t"]].round(2).to_string(index=False))
