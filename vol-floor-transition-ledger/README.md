# Volatility-Floor Transition Ledger — Close-Only vs. Hard Removal in a Greedy Dynamic Optimizer

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/garcia42/research-notebooks/blob/main/vol-floor-transition-ledger/vol_floor_transition_ledger.ipynb)

Standalone, reproducible research notebook placing a same-prior **transition ledger** directly beside a multi-asset **Close-Only (`reduce_only`) vs. Hard Removal** volatility-floor comparison inside a discrete greedy integer dynamic optimizer.

When a volatility-targeted systematic portfolio enforces a minimum-volatility floor, headline gross-notional comparisons conflate two distinct effects: what the volatility screen directly blocked or liquidated (`ΔNotional_direct`), and net other-leg changes (`ΔNotional_reallocated = +Adds − Trims`) as the integer optimizer reallocates exposure across surviving contracts. Logging both side-by-side separates screen mechanics from optimizer reallocation.

## Contents (`vol_floor_transition_ledger.ipynb`)

1. **Universe, Volatilities & Floor Crossings (`2014–2026`, `80` warm-up weeks + `569` completed simulation weeks from `2016–2026`):** 17 liquid public ETFs across correlated Rates/Bonds, FX, Equities, and Commodities clusters — warming up the causal `5.0%` floor / `6.0%` 2-week re-entry hysteresis state over `2014–2015` (reporting `IEI` and `TIP` as pre-existing below-floor markets entering `2016-01-08`) and tracking `30` in-sample downward crossings across `9` rates & FX markets, with stale-tail validation and `LOCAL_DATA_DIR` / `CACHE_SAVE_DIR` offline CSV hooks.
2. **Faithful Greedy Dynamic Optimizer & Policy Rules:** Self-contained implementation of the discrete greedy integer optimizer (starting from `w = 0`, stepping 1 contract at a time to minimize tracking error $\sqrt{(w - w^*)^T \Sigma (w - w^*)}$ plus shadow-weighted trade costs, with tracking-error buffering, partial adjustment, and capital-scaled convergence bounds) comparing `Baseline`, `Close-Only`, and `Hard Removal`, plus unit self-checks.
3. **Side-by-Side Stateful Policy Comparison (vs. Independent Baseline, `$500k` account):** Full-history gross notional (`-15.6%` Close-Only vs. `-21.7%` Hard Removal), leverage (`2.50×` vs. `2.32×`, baseline `2.96×`), ex-ante portfolio volatility (`15.78%` vs. `16.07%`, baseline `16.01%`), tracking error vs. full-universe ideal (`3.20%` vs. `4.77%`), annual turnover (`-16.5%` vs. `-14.5%`), and buffer-hold rate.
4. **The Transition Ledger (Core Contribution):** Complete leave-one-out same-prior crossing ledger (all `30` in-sample crossings, with `in_buf` flag, signed trade actions distinguishing `blocked_add`, `blocked_reversal`, `allowed_reduce`, `forced_exit`, `held_in_buffer`, `unchanged_non_buffer`, and `flat_no_trade`, positive additions vs. other-leg trims, and independent portfolio-total identity checks) plus full `501`-week ongoing attribution (`26.0%` notional / `50.2%` risk 1-step offset under Close-Only; `19.9%` notional / `63.0%` risk under Hard Removal).
5. **Attribution Visuals & Sensitivity Checks:** Multi-panel time series with crossing markers, annual direct-vs.-reallocated decompositions, absorber attribution charts of positive gross additions on direct-cut weeks (`64.8%` same-class at `ρ = 0.48` under Close-Only vs. `18.1%` same-class at `ρ = 0.19` under Hard Removal), and sensitivity sweeps across account sizes (`$250k–$2.5M`) and volatility floor thresholds (`4%–7%`).

## Requirements

Only standard Python libraries (`requests`, `pandas`, `numpy`, `matplotlib`) — no API keys and no proprietary datasets.

---

*For informational and research discussion purposes only; nothing here is investment advice.*
