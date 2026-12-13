# Volatility-Floor Transition Ledger — Close-Only vs. Hard Removal in a Greedy Dynamic Optimizer

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/garcia42/research-notebooks/blob/main/vol-floor-transition-ledger/vol_floor_transition_ledger.ipynb)

Standalone, reproducible research notebook placing a same-prior **transition ledger** directly beside a multi-asset **Close-Only (`reduce_only`) vs. Hard Removal** volatility-floor comparison inside a discrete greedy integer dynamic optimizer.

When a volatility-targeted systematic portfolio enforces a minimum-volatility floor, headline gross-notional comparisons conflate two post-reoptimization effects: screened-leg gross-notional differences (`ΔDirect`) and net other-leg reallocation (`ΔReallocated = +Adds + -Trims`) across surviving contracts. Logging both side-by-side from the same prior holdings separates screened-leg changes from optimizer reallocation.

## Contents (`vol_floor_transition_ledger.ipynb`)

1. **Universe, Volatilities & Floor Crossings (`2014–2026`, `80` warm-up weeks + `569` completed US exchange weeks from `2016–2026`):** 17 liquid public ETFs across correlated Rates/Bonds, FX, Equities, and Commodities clusters — initializing the causal `5.0%` floor / `6.0%` 2-week re-entry hysteresis state from each market's first valid weekly vol bar and warming up over `2014–2015` (reporting `IEI` and `TIP` as pre-existing below-floor markets entering `2016-01-08`) to track `30` in-sample downward crossings across `9` rates & FX markets, with NYSE Rule 7.2 session calendar validation (rejecting any empty series or any missing scheduled session across `[START_DATE, END_DATE]` before forward-filling) and an offline `LOCAL_DATA_DIR` CSV hook. Raw Yahoo Finance OHLCV is fetched live and not redistributed in git.
2. **Faithful Greedy Dynamic Optimizer & Policy Rules:** Self-contained discrete greedy integer optimizer (tracking error $\sqrt{(w - w^*)^T \Sigma (w - w^*)}$ plus shadow-weighted trade costs, tracking-error buffer, partial adjustment, and capital-scaled convergence bound) comparing `Baseline`, `Close-Only`, and `Hard Removal`, plus unit self-checks.
3. **Side-by-Side Stateful Policy Comparison (vs. Independent Baseline `$1,478.6k`, `$500k` account):** Full-history mean gross notional (`-15.6%` Close-Only `$1,247.5k` vs. `-21.7%` Hard Removal `$1,157.9k`), leverage (`2.50×` vs. `2.32×`, baseline `2.96×`), ex-ante volatility (`15.78%` vs. `16.07%`, baseline `16.01%`), tracking error vs. full-universe ideal (`3.20%` vs. `4.77%`), annual turnover (`-16.4%` vs. `-14.4%`), and buffer-hold rate.
4. **The Transition Ledger (Core Contribution):** Complete unfiltered leave-one-out crossing ledger (all `30` in-sample crossings, executed vs. blocked contract counts, `in_buf` flag, signed actions, untruncated 3-bucket signed reconciliation with independent all-vs.-decreases offsets, and independent portfolio-total identity checks) plus full `501`-week ongoing attribution (`26.0%` notional / `50.3%` volatility-weighted standalone-risk 1-step offset `−ΣΔRisk_reallocated / ΣΔRisk_direct` under Close-Only; `19.9%` notional / `62.9%` standalone-risk offset under Hard Removal).
5. **Attribution Visuals & Sensitivity Checks:** Multi-panel time series with crossing markers, annual screened-vs.-other-leg decompositions, absorber attribution charts of all positive gross additions on direct-cut weeks (`64.7%` any-cut-class share and overall addition-weighted 20%-shrunk PSD asset-return `ρ = 0.48`, top overall absorbers `IEF`, `TLT`, `GLD`, `BWX`, `FXY` under Close-Only vs. `18.1%` at shrunk `ρ = 0.19`, top absorbers `QQQ`, `SPY`, `EFA`, `GLD`, `DBC` under Hard Removal), and sensitivity sweeps across account sizes (`$250k–$2.5M`) and floor thresholds (`4%–7%`).

## Requirements

Only standard Python libraries (`requests`, `pandas`, `numpy`, `matplotlib`) — no API keys and no proprietary datasets.

*Optional research updates: all code and data remain free without signup; subscribe to [Plaintape on Substack](https://plaintape.substack.com) for email notices on new studies.*

---

*For informational and research discussion purposes only; nothing here is investment advice.*
