# Gold Returns After Equity Declines — Replication & Regime Extensions

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/garcia42/research-notebooks/blob/main/gold-after-equity-declines/gold_after_equity_declines_extension.ipynb)

**Full write-up & tables:** [Gold returns after equity declines: replicating 2004–2026 and extending back to 2000](https://plaintape.fund/blog/gold-after-equity-declines/) on [plaintape.fund](https://plaintape.fund/).

Companion notebook to the Decode Lab study on [xdecode.jp](https://xdecode.jp/en/decode-lab/gold-returns-after-equity-declines/) (*"Does Gold Rise After Stocks Fall? One-Day vs. One-Month Declines"*).

## Contents (`gold_after_equity_declines_extension.ipynb`)

1. **Exact Replication (`SPY` → `GLD`, `2004-12-17` – `2026-11-05`):** Reproduces the published `20d → 20d` decile table (`N = 5,506`, `+1.85%` Q1 vs `+0.88%` overall, `2.10×`, `62.3%` hit rate, `+0.55%` Q10) using public Yahoo Finance data — with an optional 2-line local CSV hook if you prefer plugging in your own `XAU/USD` + `SPY` series.
2. **Overlap-Adjusted Diagnostics & Look-Ahead Toggle:** Newey-West HAC standard errors, circular block-bootstrap 95% CIs, distinct selloff episode counts, causal expanding-window deciles, and per-year return contribution bars.
3. **Pre-GLD Extension (`2000-09` – `2004-12` via public `GC=F`):** Extends the check back four years before `GLD`'s launch to include the dot-com bear market (`18` Q1 episodes / `199` days, episode-by-episode table).
4. **Conditional Volatility & Excess-Over-Cash (`^IRX`):** Compares raw return ratios against forward volatility scaling (~1.3× vol jump in Q1) and 3-month T-bill financing drag across low-rate vs. `>=3%` rate regimes.
5. **Exploratory Macro & Liquidation Splits (`^TNX`, prior 20d gold, `DX-Y.NYB`):** Tests causal trailing 20-day splits separating rate-shock vs. growth-scare selloffs and simultaneous liquidations vs. already-priced-in rallies, with Newey-West `t`-stats.

## Requirements

Only standard Python libraries (`requests`, `pandas`, `numpy`, `scipy`, `matplotlib`) — no API keys and no proprietary datasets.

*Optional research updates: all code and data remain free without signup; subscribe to [Plaintape on Substack](https://plaintape.substack.com) for email notices on new studies.*

---

*For informational and research discussion purposes only; nothing here is investment advice.*
