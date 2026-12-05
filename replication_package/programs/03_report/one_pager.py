"""One-page summary of the MFD replication and stress tests -> results/replication/MFD_onepager.pdf"""
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "replication" / "MFD_onepager.pdf"
FIG = ROOT / "results" / "replication" / "figures"

pdfmetrics.registerFont(TTFont("Seg", "C:/Windows/Fonts/segoeui.ttf"))
pdfmetrics.registerFont(TTFont("SegB", "C:/Windows/Fonts/segoeuib.ttf"))
pdfmetrics.registerFont(TTFont("SegI", "C:/Windows/Fonts/segoeuii.ttf"))
pdfmetrics.registerFontFamily("Seg", normal="Seg", bold="SegB", italic="SegI", boldItalic="SegB")

INK, GREY, BLUE, ORANGE = colors.HexColor("#191919"), colors.HexColor("#6b6b6b"), colors.HexColor("#257de0"), colors.HexColor("#f47230")
RULE = colors.HexColor("#d9d9d9")

body = ParagraphStyle("b", fontName="Seg", fontSize=8.5, leading=11, textColor=INK, alignment=TA_LEFT)
small = ParagraphStyle("s", parent=body, fontSize=7.2, leading=9, textColor=GREY)
bullet = ParagraphStyle("bl", parent=body, leftIndent=8, bulletIndent=0, spaceAfter=2)
h = ParagraphStyle("h", parent=body, fontName="SegB", fontSize=10, leading=12.5, spaceBefore=7, spaceAfter=3, textColor=INK)
title = ParagraphStyle("t", parent=body, fontName="SegB", fontSize=15, leading=18)
sub = ParagraphStyle("st", parent=body, fontSize=8.2, leading=10.5, textColor=GREY)
cell = ParagraphStyle("c", parent=body, fontSize=7.6, leading=9.2)
cellb = ParagraphStyle("cb", parent=cell, fontName="SegB")


def B(t):
    return Paragraph(t, bullet, bulletText="\u2022")


def tbl(rows, widths, hl_rows=()):
    data = [[Paragraph(str(c), cellb if i == 0 else cell) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths)
    st = [("LINEBELOW", (0, 0), (-1, 0), 0.6, INK), ("LINEBELOW", (0, -1), (-1, -1), 0.6, INK),
          ("TOPPADDING", (0, 0), (-1, -1), 1.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.2),
          ("LEFTPADDING", (0, 0), (-1, -1), 2), ("RIGHTPADDING", (0, 0), (-1, -1), 2), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]
    for r in hl_rows:
        st.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#fdeee6")))
    t.setStyle(TableStyle(st))
    return t


m = "\u2212"
LW, RW = 3.55 * inch, 3.85 * inch

# ------------------------------------------------------------------ left column
left = [
    Paragraph("1  Replication: the paper\u2019s numbers reproduce", h),
    tbl([["", "Paper", "Ours"],
         ["H\u2212L spread, EW (%/mo)", f"{m}1.33 (t {m}5.64)", f"{m}1.31 (t {m}5.36)"],
         ["H\u2212L spread, VW (%/mo)", f"{m}1.09 (t {m}4.32)", f"{m}1.01 (t {m}3.85)"],
         ["Mean MFD (annualised)", "1.93", "1.92"],
         ["Table 3 cells (346), corr.", "", "≥ 0.997"],
         ["Aggregate MFD (Fig. 1), corr.", "", "0.995"],
         ["Annual Sharpe, EW / VW", "≈ 0.83 / 0.64 (implied)", "0.85 / 0.59"]],
        [1.45 * inch, 1.1 * inch, 1.0 * inch]),
    Paragraph("Sharpe for the market over the same months: 0.51. Full spec rebuilt: 100 random-forest \u201cinvestors\u201d, 120-month rolling window, JKP/WRDS data, "
              "formation months 1976:08\u20132022:11; extension to 2025:11.", small),

    Paragraph("2  What survives (concede these)", h),
    B("<b>Sign is robust to fat tails.</b> 12 heavy-tail-robust tests (Ibragimov\u2013M\u00fcller, block bootstrap, sign/Wilcoxon, "
      f"trimmed means, decile medians, winsorised) all significant; median EW spread ({m}1.56) exceeds the mean."),
    B(f"<b>Not just volatility or lottery demand.</b> MFD survives IVOL and MAX double sorts (EW 0.75, t 6.0) and "
      f"Fama\u2013MacBeth with IVOL, MAX, turnover, size, spread (t {m}5.4)."),
    B("<b>No hidden-crash bias in the mean.</b> Cirillo\u2013Taleb shadow mean 1.30 vs sample 1.31%/mo."),
    B(f"<b>MFD is a clean measure.</b> Bounded by construction (GPD \u03be = {m}0.33, max/median 4.7\u00d7) whereas analyst "
      "dispersion (AFD) has \u03b1 \u2248 1.2, i.e. infinite variance."),

    Paragraph("3  Fat-tail diagnostics (Taleb, <i>Statistical Consequences of Fat Tails</i>)", h),
    B("<b>Infinite kurtosis everywhere.</b> Hill \u03b1 of stock returns 2.9\u20133.7 in every MFD decile (\u03b1 &lt; 4). "
      "One stock-month = 43% of the pooled 4th-moment sum; one month = 48% for the EW spread (excess kurtosis 10.5)."),
    B("<b>556 months are worth ~217.</b> \u03ba(1,30) = 0.26 for EW vs 0.16 for the market; scaling the effective sample "
      "takes EW t from 5.4 to \u2248 3.3 (heuristic)."),
    B("<b>The p-value is one draw.</b> Trailing 10-year t is insignificant in 34% (EW) / 58% (VW) of windows."),
    B("<b>Ensemble \u2260 time average.</b> EW trade ruined above 2.46\u00d7 leverage by one month (+40.7% for high-MFD, "
      "Feb 2000); 3\u00d7 leverage \u2192 100% drawdown."),
    B("<b>Profit is concentrated.</b> Best 5% of months = 51% (EW) / 74% (VW) of total profit; "
      "significance lost after removing 35 / 22 best months."),
    B("<b>Table 1 reports Sd\u2019s that do not exist.</b> SIZE, ILLIQ and AFD have \u03b1 \u2248 1.2\u20131.4; in the High-MFD "
      "decile 1% of stock-months produce 36% of the variance (7% of the MAD)."),
]

# ------------------------------------------------------------------ right column
from reportlab.lib.utils import ImageReader
iw, ih = ImageReader(str(FIG / "weak_attrition.png")).getSize()
img = Image(str(FIG / "weak_attrition.png"), width=RW, height=RW * ih / iw)
iw2, ih2 = ImageReader(str(FIG / "weak_costs_legs.png")).getSize()
img2 = Image(str(FIG / "weak_costs_legs.png"), width=RW, height=RW * ih2 / iw2)
right = [
    Paragraph("4  What breaks: the investable premium has gone", h),
    tbl([["Low\u2212High, %/mo (t)", "1976\u201399", "2003\u20132022:11", "Post-paper 22:12\u201325:11"],
         ["VW, paper sort", "1.20 (4.6)", "0.30 (0.8)", f"{m}0.91 ({m}0.9)"],
         ["EW, paper sort", "1.32 (4.5)", "0.87 (2.8)", "1.19 (1.2)"],
         ["EW, excluding microcaps", "", "0.31 (1.1)", ""],
         ["EW, net of trading costs*", "", "0.00 (0.0)", ""],
         ["VW, net of trading costs*", "", f"{m}0.48 ({m}1.3)", ""]],
        [1.45 * inch, 0.68 * inch, 0.82 * inch, 0.9 * inch], hl_rows=(1, 4, 5)),
    Spacer(1, 3),
    img,
    B("<b>Short leg and microcaps.</b> ~70% of the EW spread is shorting high-MFD stocks; 58% of that decile are microcaps "
      "(vs 35% in Low). Since 2003 the long leg earns 0.13 (t 1.2)."),
    B("<b>Mechanical MFD.</b> Strip out |mean forecast|, characteristic extremity and IVOL and residual MFD does not price "
      "(EW 0.21, t 1.4). A bounded signal is mostly flagging stocks at the edges of characteristic space."),
    B("<b>Too little new data to judge.</b> At \u03ba = 0.26, detecting the in-sample premium needs ~132 post-publication "
      "months; we have 36."),
    Paragraph("* Turnover (~40\u201350% of each leg per month) \u00d7 half the Corwin\u2013Schultz spread; no cost-mitigation rules "
              "(which can roughly halve costs) and no shorting fees.", small),
    Spacer(1, 4),
    img2,
]

cols = Table([[left, right]], colWidths=[LW + 0.12 * inch, RW])
cols.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                          ("RIGHTPADDING", (0, 0), (0, 0), 0.14 * inch), ("RIGHTPADDING", (1, 0), (1, 0), 0),
                          ("LINEAFTER", (0, 0), (0, 0), 0.4, RULE)]))

bottom = Table([[Paragraph(
    "<b>Bottom line.</b> The paper replicates and its <i>sign</i> is robust to fat tails, but its <i>precision</i> is "
    "overstated (infinite-kurtosis returns, ~40% of the nominal sample information) and its <i>economic</i> claim does "
    "not hold up: the value-weighted premium has been zero since 2003 and reversed after publication, the equal-weighted "
    "survivor lives in shorted microcaps that trading costs consume, and the strategy carries a power-law crash tail that "
    "rules out leverage. MFD is a well-built, bounded disagreement measure predicting a payoff whose risk sits in jumps it "
    "cannot see.", body)]], colWidths=[LW + RW + 0.12 * inch])
bottom.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#eef4fc")),
                            ("LINEBEFORE", (0, 0), (0, 0), 2.2, BLUE),
                            ("LEFTPADDING", (0, 0), (-1, -1), 7), ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                            ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))

story = [Paragraph("Machine Forecast Disagreement: Replication and Fat-Tail Stress Test", title),
         Paragraph("Bali, Kelly, Moerke &amp; Rahman, <i>Review of Financial Studies</i> (forthcoming). "
                   "H\u2212L = High-MFD minus Low-MFD decile; the profitable trade is Low\u2212High. "
                   "t-statistics Newey\u2013West (6 lags).", sub),
         Spacer(1, 4), cols, Spacer(1, 5), bottom]

doc = SimpleDocTemplate(str(OUT), pagesize=letter, leftMargin=0.45 * inch, rightMargin=0.45 * inch,
                        topMargin=0.4 * inch, bottomMargin=0.35 * inch,
                        title="MFD replication and fat-tail stress test", author="")
doc.build(story)
print("saved", OUT)
