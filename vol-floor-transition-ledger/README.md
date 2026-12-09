# Volatility-Floor Transition Ledger — Close-Only vs. Hard Removal in a Greedy Dynamic Optimizer

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/garcia42/research-notebooks/blob/main/vol-floor-transition-ledger/vol_floor_transition_ledger.ipynb)

Standalone, reproducible research notebook placing a causal **transition ledger** directly beside a multi-asset **Close-Only (`reduce_only`) vs. Hard Removal** volatility-floor comparison inside a discrete greedy integer dynamic optimizer.

When a volatility-targeted systematic portfolio enforces a minimum-volatility floor, headline gross-notional comparisons conflate two distinct effects: what the volatility screen directly blocked or liquidated (`ΔNotional_direct`), and what the integer optimizer quietly reallocated into surviving contracts (`ΔNotional_reallocated`). Logging both side-by-side on every floor crossing and weekly rebalance cleanly separates screen mechanics from optimizer substitution.

## Contents (`vol_floor_transition_ledger.ipynb`)

1. **Universe, Volatilities & Floor Crossings (`2014–2026`, `570` weekly rebalances from `2016–2026`):** 17 liquid public ETFs across correlated Rates/Bonds, FX, Equities, and Commodities clusters — tracking `32` downward crossings across `9` rates & FX markets under a causal `5.0%` volatility floor (`6.0%` 2-week re-entry hysteresis), with an optional local CSV directory hook.
2. **Faithful Greedy Dynamic Optimizer & Policy Rules:** Self-contained implementation of the discrete greedy integer optimizer (starting from `w = 0`, stepping 1 contract at a time to minimize tracking error $\sqrt{(w - w^*)^T \Sigma (w - w^*)}$ plus shadow-weighted trade costs, with tracking-error buffering and partial adjustment) comparing `Baseline`, `Close-Only`, and `Hard Removal`, plus a 2-asset unit self-check.
3. **Side-by-Side Policy Comparison:** Gross notional, leverage (`Mean` and `P95`), ex-ante portfolio volatility, tracking error to the full-universe ideal portfolio, turnover, transaction costs, and buffer-hold rates (`-15.6%` gross notional & `-16.4%` turnover under Close-Only vs. `-21.7%` gross notional & `4.77%` tracking error under Hard Removal).
4. **The Transition Ledger (Core Contribution):** Leave-one-out causal crossing-event ledger (`N = 32`) and full `502`-week below-floor attribution showing existing position, trade action (`blocked_add`, `allowed_reduce`, `forced_exit`, `held_in_buffer`), `ΔNotional_direct`, `ΔNotional_reallocated`, exact `ΔNotional_net`, risk-vs.-notional offset ratios (`25.9%` notional / `50.2%` risk under Close-Only; `20.0%` notional / `63.0%` risk under Hard Removal), and specific absorbing contracts with correlation `ρ`.
5. **Attribution Visuals & Sensitivity Checks:** Multi-panel time series with crossing markers, annual direct-vs.-reallocated decompositions, absorber attribution charts (`64.8%` same-class sibling substitution at `ρ = 0.48` under Close-Only vs. `18.2%` same-class / `ρ = 0.19` cross-asset renormalization under Hard Removal), and sensitivity sweeps across account sizes (`$250k–$2.5M`) and volatility floor thresholds (`4%–7%`).

## Requirements

Only standard Python libraries (`requests`, `pandas`, `numpy`, `scipy`, `matplotlib`) — no API keys and no proprietary datasets.

---

*For informational and research discussion purposes only; nothing here is investment advice.*
