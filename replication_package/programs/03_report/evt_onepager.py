"""One-page fat-tail audit of "Machine Forecast Disagreement" -> results/replication/MFD_fat_tail_audit.pdf"""
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "replication" / "MFD_fat_tail_audit.pdf"
FIG = ROOT / "results" / "replication" / "figures"

pdfmetrics.registerFont(TTFont("Seg", "C:/Windows/Fonts/segoeui.ttf"))
pdfmetrics.registerFont(TTFont("SegB", "C:/Windows/Fonts/segoeuib.ttf"))
pdfmetrics.registerFont(TTFont("SegI", "C:/Windows/Fonts/segoeuii.ttf"))
pdfmetrics.registerFontFamily("Seg", normal="Seg", bold="SegB", italic="SegI", boldItalic="SegB")

INK, GREY, BLUE, ORANGE = colors.HexColor("#191919"), colors.HexColor("#6b6b6b"), colors.HexColor("#257de0"), colors.HexColor("#f47230")
body = ParagraphStyle("b", fontName="Seg", fontSize=8.3, leading=10.6, textColor=INK)
small = ParagraphStyle("s", parent=body, fontSize=7, leading=8.8, textColor=GREY)
h = ParagraphStyle("h", parent=body, fontName="SegB", fontSize=10, leading=12.5, spaceBefore=6, spaceAfter=3)
title = ParagraphStyle("t", parent=body, fontName="SegB", fontSize=15.5, leading=18.5)
sub = ParagraphStyle("st", parent=body, fontSize=8.4, leading=10.8, textColor=GREY)
cell = ParagraphStyle("c", parent=body, fontSize=7.4, leading=9.0)
cellb = ParagraphStyle("cb", parent=cell, fontName="SegB")
m = "\u2212"
W = letter[0] - 0.9 * inch

ROWS = [
    ["What the paper’s main tables do", "What the data show (our replication)", "Consequence"],
    ["Newey\u2013West t-stats on the long-short spread, which presume finite 4th moments of the strategy\u2019s monthly returns",
     f"The EW spread\u2019s loss tail has Hill \u03b1 = <b>1.96</b> (se 0.45; GPD-implied \u2248 3.5); max-to-sum at p = 4: one month = "
     f"<b>48%</b> of the 4th-moment sum; excess kurtosis 10.5 is one month. Source: stock returns have \u03b1 2.9\u20133.7 in every "
     f"decile, and averaging ~400 such stocks thins the tail only slowly",
     "The t-stats have no reliable reference distribution; heavy-tail-robust tests (below) are needed to trust even the sign"],
    ["Treats 556 months as 556 independent Gaussian-like draws (t = 5.4)",
     f"Taleb\u2019s \u03ba(1,30) = <b>0.26</b> for the EW spread vs 0.16 for the market: the mean converges far more slowly",
     "556 months carry the information of ~<b>217</b>; t 5.4 \u2192 \u2248 3.3 (heuristic scaling)"],
    ["Reports one full-sample p &lt; 0.001",
     "Trailing 10-year t is insignificant in <b>34%</b> (EW) / <b>58%</b> (VW) of windows; VW insignificant in almost every window ending after 2000",
     "The p-value is one draw from a wide meta-distribution; the premium is mostly a 1980s\u201390s phenomenon"],
    ["Summarises risk with Sd and factor alphas; no tail-risk measure",
     f"Losses of the Low\u2212High trade follow a power law: GPD \u03be = <b>0.29</b> (tail index \u2248 3.5); worst month <b>{m}40.7%</b> (Feb 2000), "
     "a ~8\u03c3 event under the fitted Normal. ES<sub>99</sub> 25.0% vs 15.8% for the market. "
     "Mean excess loss <b>rises</b> with the threshold: beyond a 5% loss the average further loss is 5.3%, beyond 10% it is 8.2%, "
     "beyond 15% it is 10.8% (VW flat at 3\u20134.5%; a Normal shrinks toward 0)",
     "The trade is short a crash tail the paper never measures: \u2018risk-adjusted\u2019 alphas omit it"],
    ["Quotes arithmetic mean returns (1.31% / month)",
     "Time-average growth peaks at 2.25\u00d7 leverage; one month <b>wipes out the account above 2.46\u00d7</b>; at 3\u00d7 max drawdown = 100% (VW 98%)",
     "Ensemble mean \u2260 what an investor compounds; the premium cannot be levered like a normal factor"],
    ["Assumes the effect is spread across the sample",
     "Best 5% of months = <b>51%</b> (EW) / <b>74%</b> (VW) of total profit; significance gone after deleting 35 / 22 best months",
     "Big gains and big losses cluster in the same episodes: 1999\u20132002 is 9% of months but 50% of the EW variance and "
     "<b>88%</b> of its 4th moment. Every risk estimate rests on one episode"],
    ["Builds a bounded signal and calls it disagreement",
     f"MFD itself is thin-tailed by construction (GPD \u03be = {m}0.33, max/median 4.7\u00d7) while returns are power-law (max/median 311\u00d7)",
     "A bounded signal ranks a power-law payoff: it cannot anticipate the jumps that carry the risk"],
]


def table():
    data = [[Paragraph(c, cellb if i == 0 else cell) for c in r] for i, r in enumerate(ROWS)]
    t = Table(data, colWidths=[1.85 * inch, 3.25 * inch, W - 5.1 * inch])
    st = [("LINEBELOW", (0, 0), (-1, 0), 0.7, INK), ("LINEBELOW", (0, -1), (-1, -1), 0.7, INK),
          ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 2.4), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.4),
          ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
    for r in range(1, len(ROWS)):
        if r % 2 == 0:
            st.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#f6f6f6")))
        st.append(("LINEBEFORE", (0, r), (0, r), 2, ORANGE))
    t.setStyle(TableStyle(st))
    return t


def img(name, width):
    iw, ih = ImageReader(str(FIG / f"{name}.png")).getSize()
    return Image(str(FIG / f"{name}.png"), width=width, height=width * ih / iw)


gw = (W - 0.15 * inch) / 2 * 0.91
figs = Table([[img("evt_crash_tail", gw), img("taleb_ergodicity", gw)]], colWidths=[gw + 0.15 * inch, gw])
figs.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
figs2 = Table([[img("taleb_kappa", gw), img("taleb_episodes", gw)]], colWidths=[gw + 0.15 * inch, gw])
figs2.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0), ("VALIGN", (0, 0), (-1, -1), "TOP")]))

fair = Paragraph(
    "<b>What survives, stated so the critique is credible.</b> The <i>sign</i> is robust: 12 heavy-tail-robust tests "
    "(Ibragimov\u2013M\u00fcller, block bootstrap, sign/Wilcoxon, trimmed and median spreads) are all significant, and the "
    "Cirillo\u2013Taleb shadow mean (1.30 vs 1.31%/mo) shows no large unseen-crash bias. The problem is not that the effect is fake: "
    "it is that its precision, stability and investability are overstated by Gaussian tools applied to power-law data.", body)

bottom = Table([[Paragraph(
    "<b>Bottom line.</b> Every inferential tool in the paper (Newey\u2013West t, Sd, Sharpe-style alphas, full-sample means) "
    "presumes moments that the data do not have. Re-done with fat-tail methods, the result is a correctly signed but "
    "imprecise, era-specific premium that sits on a power-law crash tail and is ruined by modest leverage. Its mean survives "
    "without the 1999–2002 episode; its risk <i>is</i> that episode, observed once. None of these diagnostics appears in the "
    "tables we replicated.", body)]], colWidths=[W])
bottom.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fdeee6")), ("LINEBEFORE", (0, 0), (0, 0), 2.4, ORANGE),
                            ("LEFTPADDING", (0, 0), (-1, -1), 7), ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                            ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))

story = [
    Paragraph("A Fat-Tail Audit of \u201cMachine Forecast Disagreement\u201d", title),
    Paragraph("Bali, Kelly, Moerke &amp; Rahman, <i>RFS</i>. Methods from N. N. Taleb, <i>Statistical Consequences of Fat Tails</i> (2020) "
              "and standard EVT. Our replication with JKP/WRDS data, formation months 1976:08\u20132022:11. "
              "Low\u2212High = long low-MFD decile, short high-MFD decile (the profitable trade).", sub),
    Paragraph("Seven things the paper\u2019s inference ignores", h),
    table(),
    Spacer(1, 6),
    figs,
    Spacer(1, 2),
    figs2,
    Spacer(1, 5),
    fair,
    Spacer(1, 5),
    bottom,
    Spacer(1, 3),
    Paragraph("Hill estimates: top 2% (stocks) / 10% (portfolios). GPD fitted above the 90th loss percentile. \u03ba from mean absolute "
              "deviation of n-month sums (Student-t calibrated to the Hill index). Ruin = one month with leverage \u00d7 loss \u2265 100%, "
              "before financing and borrow costs. Side note (descriptive only, no inference rests on it): Table 1 reports Sd’s for SIZE, "
              "ILLIQ and AFD, whose tail indices (≈ 1.2–1.4) imply infinite variance. Code: programs/03_report/evt_analysis.py, evt_taleb.py.", small),
]
SimpleDocTemplate(str(OUT), pagesize=letter, leftMargin=0.45 * inch, rightMargin=0.45 * inch, topMargin=0.35 * inch,
                  bottomMargin=0.25 * inch, title="Fat-tail audit of Machine Forecast Disagreement", author="").build(story)
print("saved", OUT)
