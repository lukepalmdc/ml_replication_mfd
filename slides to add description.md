
# Sections to Add



# replciation attempt results slides


## cells replicated
h2h_table_cells.png




## head to head replicated MFD
h2h_aggregate_mfd.png




## replication scorecard
R1_replication_scorecard.png


# Long Short Portfolio

## main reuslt
h2h_cumulative_spread.png


## h2h alphas
h2h_alphas.png

## decile mfd 
h2h_decile_returns.png 

shows how the strat works


# Fat Tail Checks and Returns

evt_robust_inference.png

## p value reported for whole period - rolling not siginicat since 2002 for VM
taleb_p_value.png

## mfd is thin tailed measure for fat tailed predictor
weak_table_1_tails.png

## hence losses from strat unknown
taleb_tail_diagnostics.png


#final big numbers

## shows costs eat and ew spread source
weak_leg_costs.png

## attrition 
weak_attrition.png 

# conclusion / descriptions to add
I will have to reweite this sumamry but keeping to remind me 

Our replication reproduces the paper's core result. The equal-weighted Low − High MFD spread is 1.31% per month (t = 5.4), against the paper's 1.33%, and the paper's main tables match closely. Our extensions, however, suggest the paper's own inference overstates both the robustness of the result and what it means.

The premium survives heavy-tail-robust tests (Ibragimov–Müller, bootstrap, trimmed means), so it is not a statistical artefact. But the trade's loss tail has a Hill index near 2, its worst month is −41%, and 1999–2002 accounts for half its variance and 88% of its fourth moment. The Newey–West inference and factor alphas the paper relies on assume these risks away.

The magnitude is also the most favourable of 24 standard portfolio designs. The median design earns about half as much, and the value-weighted premium the paper headlines is insignificant after 2003, absent after publication, and negative net of trading costs.

Finally, a forest trained on shuffled returns, which has nothing to learn, still earns 0.56% per month. Part of MFD therefore measures how extreme a stock's characteristics are rather than how much investors disagree, and that part has faded since 2003. A learned, tree-specific component of about 0.6% per month survives equal-weighted (t = 2.3)

Its statistical significance also withstands removing more of its best months than the equity premium does (35 vs 17). Where it differs is in its losses. The equal-weighted portfolio's loss tail is far heavier than the market's: a Hill index near 2 against 3.6, excess kurtosis of 10.5 against 1.9, and a worst month of −41% against −23%. It would have been wiped out at about 2.5× leverage, compared with about 4.3× for the market. .

We conclude that MFD captures a real but modest, equal-weighted, small-cap mispricing signal concentrated in hard-to-short stocks, not the robust, investable disagreement premium the paper describes.



# appendix 

# MFD, heindseight bias

## hs importance
hs_importance.png

## mfd is partially vol "Differences in the way they perceive and use data" is wrong 
hs_r2_tail.png

## we fit random forest shuffled returns, strcutal cut spread
hs_learned_fade.png

## specification - model parameters dont suffer from lookback favorable but specification is
hs_spec_curve


## model params are reasonable but specification is not
param_grid.png

## hs measures
hs_measures.png

# include all the tables_pngs in appendix

 
