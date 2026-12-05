"""B2: Placebo MFD with no learning at all.

Each of 100 "investors" sees a random 76 of the 153 characteristics (as in the paper) and forecasts with
random N(0,1) weights; nothing is fitted to returns. Placebo MFD = cross-investor std of these "forecasts".
It measures only the geometry of a stock's characteristic vector (how scattered / extreme its ranks are).
If it reproduces the MFD premium, the "disagreement among learning investors" interpretation is in trouble.
Five seeds are run to show the spread across draws.
Outputs: data/hindsight/measure_b2_random_s{seed}.pq, results/hindsight/summary_measures.csv
"""
import numpy as np
import pandas as pd

from common import HD, Bar, M_FRAC, append_summary, evaluate, load_main, load_panel

P = load_panel()
X, K = P["X"], len(P["cols"])
main = load_main()
m = int(round(K * M_FRAC))
rows = []
SEEDS = [1, 2, 3, 4, 5]
bar = Bar(len(SEEDS), "B2 random-weight placebo")
for j, seed in enumerate(SEEDS):
    rng = np.random.default_rng(seed)
    W = np.zeros((K, 100), np.float32)
    for k in range(100):
        S = rng.choice(K, m, replace=False)
        W[S, k] = rng.standard_normal(m)
    F = np.empty((len(X), 100), np.float32)
    for a in range(0, len(X), 200_000):
        F[a:a + 200_000] = X[a:a + 200_000] @ W
    meas = pd.DataFrame({"date": P["date"], "permno": P["permno"], "value": F.std(axis=1, ddof=1)})
    meas.to_parquet(HD / f"measure_b2_random_s{seed}.pq")
    rows += evaluate(meas, f"Random weights, no learning (B2, seed {seed})", main)
    bar.show(j + 1)
bar.close()
s = append_summary(rows)
show = s[s.measure.str.startswith("Random weights") | (s.measure == "Real MFD (paper)")]
print(show[show.period != "post"].round(3).to_string(index=False))
