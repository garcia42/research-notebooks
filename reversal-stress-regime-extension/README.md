# Reversal and the Price of Liquidity, 2000–2026: Out-of-Sample Volatility Cut-offs

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/garcia42/research-notebooks/blob/main/reversal-stress-regime-extension/reversal_stress_regime_extension.ipynb)

Extends Delphic Alpha's [*Lesson of the Week #9: Reversal and the Price of Liquidity*](https://delphicalpha.substack.com/p/lesson-of-the-week-9-reversal-and) (Dec 12, 2026) back to 2000, with volatility cut-offs that only use the past. That post tested 1, 2, 5, 10 and 21-day cross-sectional reversal on the Alpha Generation Course's 40 large-cap stocks over 2015–2026. It found almost nothing on average (gross Sharpe −0.05 to 0.11). It also found that the 5-day rule earned 0.46 after high-volatility months and −0.86 after calm ones, using whole-sample cut-offs that it said *"describe the data rather than forming a trading rule"*.

**Scope.** This is an **independent, survivorship-bias-free public-data extension proxy**. It is **not** Delphic Alpha's 40-stock course panel, and it is **not** Plaintape's managed futures trading program. No account traded these rules.

## Setup

* **Data:** Yahoo Finance via `yfinance`, adjusted closes (`auto_adjust=True`), `2000-01-03` to `2026-12-14`: 6,778 trading days, zero missing or misaligned values across all ten tickers.
* **Universe:** the nine Select Sector SPDR ETFs (`XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV, XLY`), all listed in Dec 1998, so no survivorship selection. `SPY` supplies prior-month volatility.
* **Book:** at close *t*, rank the ETFs by their last *L*-day return, `d = rank − mean(rank)`, `w = −d / Σ|d|` (dollar-neutral, gross 1.0, long losers). The book earns *t* → *t+1*. A one-day lag check earns *t+1* → *t+2* instead.
* **Turnover** traded at *t*: `Σ|h[t] − h[t−1]·(1+r[t])|`, the drift-adjusted change in holdings. Costs are charged as `bps × turnover`.
* **Regime:** `vol[t] = std(SPY daily returns t−20..t, ddof=1) × √252`, known at close *t*. Cut-off schemes:
  * (a) 2015–26 in-sample terciles (10.2% / 15.5%) and Delphic Alpha's fixed 10% / 15%;
  * (b) 2000–26 in-sample terciles (10.8% / 17.0%);
  * (c) causal expanding terciles from `vol` up to *t−1*, evaluated 2002–26;
  * (d) causal rolling 1,260-day terciles (expanding until five years of history exist, early 2005), evaluated 2002–26;
  * (e) terciles fit on 2000–2014 (11.5% / 18.0%) and frozen for 2015–2026.

## Headline results (gross annualized Sharpe, *t* → *t+1*)

5-day look-back, with the range across all five look-backs in brackets. HAC *t* is the Newey-West *t*-statistic (10 lags) of the stressed-minus-calm difference in mean daily return.

| Scheme | Window | Calm | Mid | Stressed | Stressed − calm HAC *t* | Look-backs with stressed > calm |
|---|---|---:|---:|---:|---:|:---:|
| (a1) fixed 10% / 15% | 2015–26 | −0.14 | −0.48 | −0.07 | 0.02 [−0.26, 0.77] | 4 / 5 |
| (a2) in-sample terciles | 2015–26 | −0.47 | −0.42 | 0.08 | 0.63 [0.14, 1.06] | 5 / 5 |
| (b) in-sample terciles | 2000–26 | −0.55 | 0.17 | 0.97 [0.97, 1.36] | 3.62 [3.62, 4.35] | 5 / 5 |
| **(c) causal expanding** | 2002–26 | −0.40 | 0.05 | **0.93 [0.91, 1.40]** | **2.75 [2.51, 3.56]** | **5 / 5** |
| (d) causal rolling 5y | 2002–26 | −0.00 | −0.58 | 0.85 [0.76, 1.36] | 2.32 [2.28, 3.66] | 5 / 5 |
| **(e) frozen 2000–14 → test** | 2015–26 | −0.54 | −0.54 | **0.40 [0.20, 0.53]** | **1.15 [0.61, 1.35]** | **5 / 5** |

| | Value |
|---|---|
| Unconditional Sharpe, 2000–26 (all look-backs) | 0.37 – 0.57 |
| Unconditional Sharpe, 2015–26 (all look-backs) | −0.21 – 0.16 (5-day: −0.21) |
| 5-day, one-day execution lag (*t* → *t+2*), 2000–26 | 0.55 (vs 0.37 at *t* → *t+1*) |
| 5-day, causal stressed Sharpe excluding 2008–09 | 0.60 |
| 5-day by era: 2000–02 / 2008–09 / 2011 / 2015–19 / 2020 / 2022 / 2023–26 | 1.24 / 1.43 / 0.07 / −0.32 / 0.70 / **−1.42** / 0.04 |
| 5-day daily book: turnover / gross bps per dollar traded (2002–26) | 62% a day / 1.1 bps |
| 5-day daily book: net Sharpe at 2 bps / 5 bps / 2-5-10 bps by regime | −0.19 / −0.82 / −0.80 |
| 5-day weekly, stressed-only (causal): turnover / breakeven | 7% a day / 13 bps |
| 5-day weekly, stressed-only: net Sharpe at 2 bps / 5 bps / 2-5-10 bps | 0.38 / 0.28 / 0.13 |

**Reading it:**
1. Delphic Alpha's "nothing on average" reproduces on this ETF panel for 2015–26.
2. The stress split survives **strictly causal** cut-offs back to 2002 at all five look-backs.
3. On the frozen 2015–26 test the sign holds at 5 of 5 look-backs, but *t* ≤ 1.4.
4. The long-history result leans on 2000–02 and 2008–09.
5. 2022, a high-volatility year, was the worst: −1.42 overall and −1.06 on its stressed days.
6. On this panel the in-sample 2015–26 split is fragile: moving the cut-offs from 10.2% / 15.5% to 10% / 15% turns the 5-day stressed Sharpe from +0.08 to −0.07.
7. The daily book does not clear 2 bps per dollar traded. The weekly stressed-only variant does on paper, but it was chosen after seeing this data, so treat it as a hypothesis to test on new data.

## Files

* [`reversal_stress_regime_extension.ipynb`](./reversal_stress_regime_extension.ipynb): executed notebook. It runs top to bottom in Colab: it installs `yfinance`, embeds the library, and draws every table and chart.
* [`run_study.py`](./run_study.py): standalone script (`python run_study.py`) that writes `results/*.csv` (git-ignored; regenerated on each run), `results/data_manifest.json` and the two charts.
* [`test_run_study.py`](./test_run_study.py): 17 unit tests on synthetic data. They check no look-ahead (rewriting the future leaves signals, volatility and cut-offs unchanged; causal cut-offs exclude day *t*; returns are earned at *t+1* / *t+2*), the exact weight and drift-adjusted turnover arithmetic, weekly rebalance timing, frozen train/test cut-offs, HAC *t*-statistics, and that the notebook embeds `run_study.py` verbatim. Run with `python -m pytest test_run_study.py -q`.
* [`charts/sharpe_by_regime_scheme.png`](./charts/sharpe_by_regime_scheme.png): regime Sharpe by look-back for all six cut-off schemes.
* [`charts/eras_and_costs.png`](./charts/eras_and_costs.png): 5-day cumulative return, stress-era Sharpe, and net-of-cost Sharpe for daily vs weekly and all-days vs stressed-only.

![Sharpe by regime and cut-off scheme](./charts/sharpe_by_regime_scheme.png)
![Eras and costs](./charts/eras_and_costs.png)

## Limitations

* **Nine sector ETFs, not forty stocks.** ETF reversal is an industry-level effect, not the single-stock liquidity provision the post describes. Sector membership also changed over time (the 2016 real-estate carve-out from XLF; the 2018 communication-services reshuffle out of XLK and XLY).
* **Frictionless close-to-close fills** at adjusted closes. Costs are a flat or regime-scaled charge per dollar traded, with no market impact, borrow or financing.
* **Many overlapping tests.** Five look-backs × six schemes × two execution timings; the *t*-statistics are per row, with no multiple-comparison correction.
* **Small regime samples.** The frozen 2015–26 test has 749 stressed days, concentrated in 2020 and 2022.
* **Data revisions.** Yahoo revises adjusted closes from time to time, so a re-run can move results in the second decimal.

## Requirements

`yfinance`, `pandas`, `numpy`, `matplotlib` (plus `pytest` for the tests). No API keys and no proprietary data.

*Optional research updates: all code and data remain free without signup; subscribe to [Plaintape on Substack](https://plaintape.substack.com) for email notices on new studies.*

---

> **PAST PERFORMANCE IS NOT NECESSARILY INDICATIVE OF FUTURE RESULTS.** HYPOTHETICAL OR SIMULATED PERFORMANCE RESULTS HAVE CERTAIN LIMITATIONS. UNLIKE AN ACTUAL PERFORMANCE RECORD, SIMULATED RESULTS DO NOT REPRESENT ACTUAL TRADING. ALSO, SINCE THE TRADES HAVE NOT BEEN EXECUTED, THE RESULTS MAY HAVE UNDER-OR-OVER COMPENSATED FOR THE IMPACT, IF ANY, OF CERTAIN MARKET FACTORS, SUCH AS LACK OF LIQUIDITY. SIMULATED TRADING PROGRAMS IN GENERAL ARE ALSO SUBJECT TO THE FACT THAT THEY ARE DESIGNED WITH THE BENEFIT OF HINDSIGHT. NO REPRESENTATION IS BEING MADE THAT ANY ACCOUNT WILL OR IS LIKELY TO ACHIEVE PROFIT OR LOSSES SIMILAR TO THOSE SHOWN.

*Plaintape LLC is registered with the CFTC as a Commodity Trading Advisor and is an NFA Member (NFA ID 0580378). Client inquiries are welcome. Trading advice is provided only under a written advisory agreement and applicable disclosures. Registration and NFA membership do not imply that the CFTC or NFA has approved or endorsed the firm, its trading program, or the material on this site.* This repository is research on public data, not an offer of advisory services, and nothing here is investment advice.
