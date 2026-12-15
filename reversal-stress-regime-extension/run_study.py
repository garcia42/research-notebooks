"""Short-term cross-sectional reversal vs. prior-month market volatility, 2000-2026.

Independent public-data extension of Delphic Alpha's "Lesson of the Week #9:
Reversal and the Price of Liquidity" (2026-12-12), which tested 1/2/5/10/21-day
reversal on a 40-stock course panel over 2015-2026. This script uses the nine
Select Sector SPDR ETFs (all trading since Dec 1998, so no survivorship
selection) and SPY for prior-month realized market volatility.

Conventions (all enforced by test_run_study.py):

* ``r[t]`` is the simple adjusted-close return from close ``t-1`` to close ``t``.
* Signal at close ``t`` for lookback ``L``: ``s[i,t] = P[i,t] / P[i,t-L] - 1``.
* Target weights at close ``t`` (long losers, short winners, dollar-neutral,
  gross exposure 1.0)::

      d[i,t] = rank(s[i,t]) - mean_j rank(s[j,t])      (average ranks for ties)
      w[i,t] = -d[i,t] / sum_j |d[j,t]|                 sum_i w = 0, sum_i |w| = 1

* Daily book: return earned over ``t -> t+1`` is ``sum_i w[i,t] * r[i,t+1]``.
  The 1-day execution-lag check uses ``sum_i w[i,t] * r[i,t+2]``.
* Turnover traded at close ``t`` (fraction of the 1.0 gross book)::

      TO[t] = sum_i | h[i,t] - h[i,t-1] * (1 + r[i,t]) |

  where ``h`` are post-trade holdings (fixed notional 1.0, not compounded).
  Daily book: ``h[t] = w[t]``. Weekly book: ``h`` is reset to ``w`` on every
  5th trading day and drifts with prices in between.
* Cost charged on the next return: ``net[t+1] = gross[t+1] - c[t] * TO[t]``.
* Market volatility known at close ``t``::

      vol[t] = std(r_SPY[t-20 .. t], ddof=1) * sqrt(252)

  and the return over ``t -> t+1`` is assigned the regime of ``vol[t]``.
* Causal cutoffs at ``t`` use only ``vol[.. t-1]`` (expanding, or rolling
  1,260 days); the train/test split freezes 2000-2014 cutoffs for 2015-2026.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

SECTORS = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
MARKET = "SPY"
START = "2000-01-03"
END_EXCLUSIVE = "2026-12-15"  # yfinance `end` is exclusive: last close is 2026-12-14
LOOKBACKS = [1, 2, 5, 10, 21]
VOL_WINDOW = 21
ANN = 252
CAUSAL_START = "2002-01-01"  # two-year warm-up for causal cutoffs
ROLL_WINDOW = 1260  # five years of trading days
ROLL_MIN = 1  # window grows (= expanding) until 1,260 past values exist, then rolls
TRAIN_END = "2014-12-31"
TEST_START = "2015-01-01"
FIXED_CUTS = (0.10, 0.15)  # Delphic Alpha's fixed cut-offs
REGIMES = ["calm", "mid", "stressed"]
ERAS = [
    ("2000-02 dot-com", "2000-01-01", "2002-12-31"),
    ("2008-09 GFC", "2008-01-01", "2009-12-31"),
    ("2011 euro/debt", "2011-01-01", "2011-12-31"),
    ("2015-19", "2015-01-01", "2019-12-31"),
    ("2020 COVID", "2020-01-01", "2020-12-31"),
    ("2022 inflation", "2022-01-01", "2022-12-31"),
    ("2023-26", "2023-01-01", "2026-12-31"),
]
SUBPERIODS = [  # where does the causal stressed-regime result come from?
    ("2002-07", "2002-01-01", "2007-12-31"),
    ("2008-09", "2008-01-01", "2009-12-31"),
    ("2010-14", "2010-01-01", "2014-12-31"),
    ("2015-26", "2015-01-01", "2026-12-31"),
    ("2002-26 ex 2008-09", None, None),
]
REGIME_COST_BPS = {"calm": 2.0, "mid": 5.0, "stressed": 10.0}


# ---------------------------------------------------------------- data


def download_prices(start: str = START, end: str = END_EXCLUSIVE) -> pd.DataFrame:
    """Adjusted closes (auto_adjust=True) for the nine sectors plus SPY."""
    import yfinance as yf

    raw = yf.download(
        SECTORS + [MARKET], start=start, end=end, auto_adjust=True,
        progress=False, threads=False,
    )
    prices = raw["Close"][SECTORS + [MARKET]].copy()
    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    return validate_prices(prices)


def validate_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Fail closed on a missing ticker or cell, non-positive price or index disorder.

    Checks cross-ticker alignment on the rows Yahoo returns; it does not check
    them against an exchange calendar (a session missing from all ten series
    would pass and its return would fold into the next day's).
    """
    missing = [c for c in SECTORS + [MARKET] if c not in prices.columns]
    if missing:
        raise ValueError(f"missing tickers: {missing}")
    if not prices.index.is_monotonic_increasing or prices.index.has_duplicates:
        raise ValueError("price index must be strictly increasing")
    if prices.isna().to_numpy().any():
        bad = prices.isna().sum()
        raise ValueError(f"missing prices (misaligned days): {bad[bad > 0].to_dict()}")
    if (prices <= 0).to_numpy().any():
        raise ValueError("non-positive price")
    return prices[SECTORS + [MARKET]]


def data_manifest(prices: pd.DataFrame) -> dict:
    stale = {c: int((prices[c].diff() == 0).sum()) for c in prices.columns}
    return {
        "source": "Yahoo Finance via yfinance, auto_adjust=True (adjusted close)",
        "tickers": list(prices.columns),
        "first_date": prices.index[0].strftime("%Y-%m-%d"),
        "last_date": prices.index[-1].strftime("%Y-%m-%d"),
        "n_trading_days": int(len(prices)),
        "n_missing_values": int(prices.isna().to_numpy().sum()),
        "unchanged_close_days": stale,
    }


# ---------------------------------------------------------------- signal & book


def returns_from_prices(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change()


def reversal_weights(prices: pd.DataFrame, lookback: int) -> pd.DataFrame:
    """Rank-demeaned, gross-1.0, dollar-neutral reversal weights set at close t."""
    signal = prices[SECTORS] / prices[SECTORS].shift(lookback) - 1.0
    ranks = signal.rank(axis=1, method="average")
    demeaned = ranks.sub(ranks.mean(axis=1), axis=0)
    gross = demeaned.abs().sum(axis=1)
    weights = -demeaned.div(gross.where(gross > 0), axis=0)
    return weights  # NaN rows until `lookback` returns exist (or all signals tie)


def simulate(weights: pd.DataFrame, returns: pd.DataFrame, rebalance_every: int = 1,
             exec_lag: int = 0) -> pd.DataFrame:
    """Hold-and-drift simulation on fixed notional 1.0.

    Row ``t`` of the output holds ``turnover`` traded at close ``t`` and
    ``gross``, the return earned on those holdings over the next interval:
    ``t -> t+1`` (exec_lag=0) or ``t+1 -> t+2`` (exec_lag=1, i.e. the trade
    decided at close ``t`` is only filled at close ``t+1``). With exec_lag=1
    the ``turnover`` column is NOT lag-adjusted (it is the unlagged book's);
    lagged books are used for gross returns only, never for costs.
    A live day with no valid target (all signals tied) trades nothing.
    """
    w = weights.to_numpy(dtype=float)
    r = returns[SECTORS].reindex(weights.index).to_numpy(dtype=float)
    n = len(w)
    held = np.zeros(w.shape[1])
    turnover = np.full(n, np.nan)
    gross = np.full(n, np.nan)
    live = False
    since = 0
    for t in range(n):
        drifted = held * (1.0 + np.nan_to_num(r[t])) if live else held
        if not np.isnan(w[t]).any():
            if not live or since % rebalance_every == 0:
                new = w[t]
            else:
                new = drifted
            turnover[t] = np.abs(new - drifted).sum()
            held = new
            live = True
            since += 1
        else:
            held = drifted
            if live:
                turnover[t] = 0.0
        nxt = t + 1 + exec_lag
        if live and nxt < n:
            gross[t] = float(held @ np.nan_to_num(r[nxt]))
    out = pd.DataFrame({"turnover": turnover, "gross": gross}, index=weights.index)
    return out


def stressed_only_weights(weights: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    """Target ``w`` on days labelled stressed, 0 on calm/mid, NaN where unknown.

    A known calm/mid label wins over an invalid (all-tied) signal, so the daily
    book is flat on every non-stressed day. A weekly
    simulation of these targets only looks at the label on its rebalance days
    and drifts in between, so it can carry a stressed-day book into calm days.
    """
    labels = labels.reindex(weights.index)
    stressed = labels == "stressed"
    out = weights.where(stressed, 0.0)
    out.loc[(stressed & weights.isna().any(axis=1)) | labels.isna()] = np.nan
    return out


def market_vol(prices: pd.DataFrame, window: int = VOL_WINDOW) -> pd.Series:
    """Annualized realized SPY vol over the `window` returns ending at close t."""
    r = prices[MARKET].pct_change()
    return r.rolling(window, min_periods=window).std(ddof=1) * np.sqrt(ANN)


# ---------------------------------------------------------------- cutoffs & regimes


def static_cutoffs(vol: pd.Series, start: str | None = None, end: str | None = None):
    v = vol.loc[start:end].dropna()
    return float(v.quantile(1 / 3)), float(v.quantile(2 / 3))


def expanding_cutoffs(vol: pd.Series, min_periods: int = 1) -> pd.DataFrame:
    """Tercile cut-offs at t from vol[.. t-1] only."""
    past = vol.shift(1)
    lo = past.expanding(min_periods=min_periods).quantile(1 / 3)
    hi = past.expanding(min_periods=min_periods).quantile(2 / 3)
    return pd.DataFrame({"lo": lo, "hi": hi})


def rolling_cutoffs(vol: pd.Series, window: int = ROLL_WINDOW,
                    min_periods: int = ROLL_MIN) -> pd.DataFrame:
    """Tercile cut-offs at t from the last `window` values of vol[.. t-1]."""
    past = vol.shift(1)
    lo = past.rolling(window, min_periods=min_periods).quantile(1 / 3)
    hi = past.rolling(window, min_periods=min_periods).quantile(2 / 3)
    return pd.DataFrame({"lo": lo, "hi": hi})


def classify(vol: pd.Series, lo, hi) -> pd.Series:
    """calm: vol < lo; stressed: vol > hi; mid otherwise. NaN where unknown."""
    lo = pd.Series(lo, index=vol.index) if np.isscalar(lo) else lo.reindex(vol.index)
    hi = pd.Series(hi, index=vol.index) if np.isscalar(hi) else hi.reindex(vol.index)
    lab = pd.Series(np.where(vol < lo, "calm", np.where(vol > hi, "stressed", "mid")),
                    index=vol.index, dtype=object)
    lab[vol.isna() | lo.isna() | hi.isna()] = np.nan
    return lab


def _window(labels: pd.Series, start, end) -> pd.Series:
    """Blank labels outside the scheme's evaluation window."""
    out = labels.copy()
    out[(out.index < pd.Timestamp(start or out.index[0])) | (out.index > pd.Timestamp(end))] = np.nan
    return out


def regime_schemes(vol: pd.Series) -> dict:
    """The six cut-off rows (five scheme families; a has two rows). Each value: (labels, start, end, description).

    Labels are NaN outside each scheme's evaluation window, so e.g. the causal
    schemes carry no label during the 2000-2001 warm-up and the frozen
    train/test scheme carries labels only for 2015-26.
    """
    end = vol.index[-1]
    is15 = static_cutoffs(vol, TEST_START)
    full = static_cutoffs(vol)
    train = static_cutoffs(vol, None, TRAIN_END)
    exp = expanding_cutoffs(vol)
    rol = rolling_cutoffs(vol)
    raw = {
        "a1 fixed 10/15%, 2015-26": (classify(vol, *FIXED_CUTS), TEST_START, end,
                                    "Delphic Alpha's fixed 10% / 15% levels"),
        "a2 IS terciles, 2015-26": (classify(vol, *is15), TEST_START, end,
                                   f"2015-26 terciles {is15[0]:.1%} / {is15[1]:.1%}"),
        "b IS terciles, 2000-26": (classify(vol, *full), None, end,
                                  f"2000-26 terciles {full[0]:.1%} / {full[1]:.1%}"),
        "c causal expanding, 2002-26": (classify(vol, exp["lo"], exp["hi"]), CAUSAL_START,
                                       end, "terciles of vol[2000 .. t-1]"),
        "d causal rolling 5y, 2002-26": (classify(vol, rol["lo"], rol["hi"]), CAUSAL_START,
                                        end, "terciles of last <=1,260 days of vol[.. t-1]\n"
                                        "(expanding until 1,260 exist, early 2005)"),
        "e train 2000-14 -> test 2015-26": (classify(vol, *train), TEST_START, end,
                                            f"frozen 2000-14 terciles {train[0]:.1%} / "
                                            f"{train[1]:.1%}"),
    }
    return {k: (_window(lab, s, e), s, e, d) for k, (lab, s, e, d) in raw.items()}


# ---------------------------------------------------------------- statistics


def sharpe(x: pd.Series) -> float:
    x = x.dropna()
    if len(x) < 2 or x.std(ddof=1) == 0:
        return float("nan")
    return float(x.mean() / x.std(ddof=1) * np.sqrt(ANN))


def nw_tstat(x: pd.Series, lags: int = 10) -> float:
    """Newey-West (Bartlett) t-statistic of the mean."""
    x = x.dropna().to_numpy(dtype=float)
    n = len(x)
    if n < lags + 2:
        return float("nan")
    e = x - x.mean()
    lrv = e @ e / n
    for k in range(1, lags + 1):
        lrv += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / np.sqrt(lrv / n)) if lrv > 0 else float("nan")


def nw_diff_tstat(x: pd.Series, a: pd.Series, b: pd.Series, lags: int = 10) -> float:
    """HAC t-stat of mean(x | a) - mean(x | b) via OLS on [1{a}, 1{b}].

    Days in neither group stay in the series with zero regressors (so zero
    score), which keeps the Bartlett lags in trading days rather than in
    retained observations.
    """
    keep = x.notna()
    y = x[keep].to_numpy(dtype=float)
    X = np.column_stack([a[keep].to_numpy(dtype=float), b[keep].to_numpy(dtype=float)])
    n = len(y)
    if n < lags + 4 or X[:, 0].sum() < 2 or X[:, 1].sum() < 2:
        return float("nan")
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    u = (y - X @ beta)[:, None] * X
    S = u.T @ u
    for k in range(1, lags + 1):
        g = u[k:].T @ u[:-k]
        S += (1 - k / (lags + 1)) * (g + g.T)
    V = xtx_inv @ S @ xtx_inv
    c = np.array([1.0, -1.0])
    var = float(c @ V @ c)
    return float(c @ beta / np.sqrt(var)) if var > 0 else float("nan")


def regime_table(ret: pd.Series, labels: pd.Series, start=None, end=None) -> pd.DataFrame:
    """Sharpe / mean / N / NW-t per regime (+ all days) inside [start, end].

    The stressed-minus-calm t-stat sees every trading day in the window
    (unlabelled days, e.g. an excluded sub-period, enter with zero regressors),
    so its HAC lags stay in trading days.
    """
    r = ret.loc[start:end]
    lab = labels.reindex(r.index)
    diff_t = nw_diff_tstat(r, lab == "stressed", lab == "calm")
    ok = r.notna() & lab.notna()
    r, lab = r[ok], lab[ok]
    rows = {}
    for g in REGIMES + ["all"]:
        x = r if g == "all" else r[lab == g]
        rows[g] = {"sharpe": sharpe(x), "mean_bps": x.mean() * 1e4, "n": int(len(x)),
                   "nw_t": nw_tstat(x)}
    out = pd.DataFrame(rows).T
    out.loc["stressed-calm", "nw_t"] = diff_t
    out.loc["stressed-calm", "sharpe"] = out.loc["stressed", "sharpe"] - out.loc["calm", "sharpe"]
    out.loc["stressed-calm", "mean_bps"] = (out.loc["stressed", "mean_bps"]
                                            - out.loc["calm", "mean_bps"])
    return out


# ---------------------------------------------------------------- study


def run_all(prices: pd.DataFrame) -> dict:
    prices = validate_prices(prices)
    rets = returns_from_prices(prices)
    vol = market_vol(prices)
    schemes = regime_schemes(vol)
    causal = schemes["c causal expanding, 2002-26"][0]
    full_is = schemes["b IS terciles, 2000-26"][0]

    books, lag1, weekly, weights = {}, {}, {}, {}
    for L in LOOKBACKS:
        weights[L] = reversal_weights(prices, L)
        books[L] = simulate(weights[L], rets)
        lag1[L] = simulate(weights[L], rets, exec_lag=1)
        weekly[L] = simulate(weights[L], rets, rebalance_every=5)

    # 1. unconditional, per lookback, full span
    def _uncond(L):
        b = books[L].dropna()
        return {"sharpe_t+1": sharpe(b["gross"]), "sharpe_t+2_lag": sharpe(lag1[L]["gross"]),
                "mean_bps_day": b["gross"].mean() * 1e4, "nw_t": nw_tstat(b["gross"]),
                "sharpe_2015-26": sharpe(b["gross"].loc[TEST_START:]),
                "turnover_day": b["turnover"].mean(),
                "gross_bps_per_dollar_traded": b["gross"].mean() / b["turnover"].mean() * 1e4}

    uncond = pd.DataFrame({L: _uncond(L) for L in LOOKBACKS}).T
    uncond.index.name = "lookback"

    # 2. regime split, every scheme x lookback, next-day and lagged
    rows = []
    for name, (lab, s, e, desc) in schemes.items():
        for L in LOOKBACKS:
            for lagname, bk in (("t+1", books[L]), ("t+2 lag", lag1[L])):
                tab = regime_table(bk["gross"], lab, s, e)
                rows.append({
                    "scheme": name, "lookback": L, "exec": lagname,
                    "calm": tab.loc["calm", "sharpe"], "mid": tab.loc["mid", "sharpe"],
                    "stressed": tab.loc["stressed", "sharpe"], "all": tab.loc["all", "sharpe"],
                    "stressed_minus_calm_nw_t": tab.loc["stressed-calm", "nw_t"],
                    "n_calm": tab.loc["calm", "n"], "n_mid": tab.loc["mid", "n"],
                    "n_stressed": tab.loc["stressed", "n"],
                })
    regime = pd.DataFrame(rows)

    # 3. same-window comparison: causal schemes restricted to the 2015-26 OOS window
    same = []
    for name in ["c causal expanding, 2002-26", "d causal rolling 5y, 2002-26",
                 "e train 2000-14 -> test 2015-26", "a2 IS terciles, 2015-26"]:
        lab = schemes[name][0]
        for L in LOOKBACKS:
            tab = regime_table(books[L]["gross"], lab, TEST_START, None)
            same.append({"scheme": name, "lookback": L,
                         **{g: tab.loc[g, "sharpe"] for g in REGIMES}})
    same_window = pd.DataFrame(same)

    # 3b. concentration: causal expanding scheme by sub-period
    conc = []
    gfc = (causal.index >= "2008-01-01") & (causal.index <= "2009-12-31")
    for name, s, e in SUBPERIODS:
        lab = causal.where(~gfc) if s is None else causal
        for L in LOOKBACKS:
            tab = regime_table(books[L]["gross"], lab, s, e)
            conc.append({"period": name, "lookback": L,
                         **{g: tab.loc[g, "sharpe"] for g in REGIMES},
                         "n_calm": tab.loc["calm", "n"], "n_stressed": tab.loc["stressed", "n"],
                         "stressed_minus_calm_nw_t": tab.loc["stressed-calm", "nw_t"]})
    concentration = pd.DataFrame(conc)

    # 4. eras, 5-day book
    g5 = books[5]["gross"]
    era_rows = []
    for name, s, e in ERAS:
        x = g5.loc[s:e].dropna()
        lab = full_is.reindex(x.index)  # descriptive: full-sample terciles cover 2000-01
        era_rows.append({
            "era": name, "days": len(x), "sharpe": sharpe(x), "ann_ret_%": x.mean() * ANN * 100,
            "sum_daily_ret_%": x.sum() * 100, "nw_t": nw_tstat(x),
            "stressed_share_%": (lab.dropna() == "stressed").mean() * 100,
            "n_unlabelled": int(lab.isna().sum()),
            "sharpe_stressed_days": sharpe(x[lab == "stressed"]),
            "sharpe_calm_days": sharpe(x[lab == "calm"]),
            "n_stressed": int((lab == "stressed").sum()), "n_calm": int((lab == "calm").sum()),
        })
    eras = pd.DataFrame(era_rows).set_index("era")

    # 5. costs: daily vs weekly, all-days vs stressed-only (causal expanding), 2002-26
    regime_bps = causal.map(REGIME_COST_BPS)
    cost_rows = []
    for L in LOOKBACKS:
        stress_w = stressed_only_weights(weights[L], causal)
        variants = {
            "daily": books[L], "weekly": weekly[L],
            "daily, stressed-only": simulate(stress_w, rets),
            "weekly, stress checked weekly": simulate(stress_w, rets, rebalance_every=5),
        }
        for vname, bk in variants.items():
            b = bk.loc[CAUSAL_START:].dropna()
            row = {"lookback": L, "variant": vname, "turnover_day": b["turnover"].mean(),
                   "gross_bps_per_dollar_traded": b["gross"].mean() / b["turnover"].mean() * 1e4
                   if b["turnover"].mean() > 0 else float("nan"),
                   "sharpe_gross": sharpe(b["gross"])}
            for c in (2.0, 5.0):
                row[f"sharpe_net_{c:g}bps"] = sharpe(b["gross"] - c / 1e4 * b["turnover"])
            row["sharpe_net_regime_2/5/10"] = sharpe(
                b["gross"] - regime_bps.reindex(b.index) / 1e4 * b["turnover"])
            row["breakeven_bps"] = (b["gross"].mean() / b["turnover"].mean() * 1e4
                                    if b["turnover"].mean() > 0 else float("nan"))
            cost_rows.append(row)
    costs = pd.DataFrame(cost_rows)

    cut_vals = {k: v[3] for k, v in schemes.items()}
    return {"manifest": data_manifest(prices), "unconditional": uncond, "regime": regime,
            "same_window": same_window, "concentration": concentration, "eras": eras, "costs": costs, "schemes": cut_vals,
            "books": books, "lag1": lag1, "weekly": weekly, "vol": vol,
            "causal_labels": causal, "returns": rets}


# ---------------------------------------------------------------- charts

STYLE = {"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False,
         "axes.grid": True, "grid.alpha": 0.25, "font.size": 10}
COLORS = {"calm": "#4C78A8", "mid": "#B0B0B0", "stressed": "#E45756"}


def chart_regimes(res: dict, path: str | Path | None = None):
    import matplotlib.pyplot as plt

    plt.rcParams.update(STYLE)
    reg = res["regime"][res["regime"]["exec"] == "t+1"]
    schemes = list(dict.fromkeys(reg["scheme"]))
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.2), sharey=True)
    x = np.arange(len(LOOKBACKS))
    for ax, name in zip(axes.flat, schemes):
        sub = reg[reg["scheme"] == name].set_index("lookback").loc[LOOKBACKS]
        for k, g in enumerate(REGIMES):
            ax.bar(x + (k - 1) * 0.27, sub[g], 0.27, color=COLORS[g], label=g)
        ax.plot(x, sub["all"], "k.", ms=9, label="all days")
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(x, [f"{L}d" for L in LOOKBACKS])
        ax.set_title(f"{name}\n{res['schemes'][name]}", fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("annualized Sharpe (gross, t→t+1)")
    axes[0, 0].legend(fontsize=8, loc="lower left", ncol=2)
    fig.suptitle("Sector-ETF short-term reversal by trailing 21-day SPY volatility regime: "
                 "in-sample vs. strictly causal cut-offs", fontsize=12)
    fig.text(0.5, 0.005, "Hypothetical, gross of costs. Nine Select Sector SPDRs, rank-weighted "
             "dollar-neutral, Yahoo adjusted closes. HYPOTHETICAL RESULTS HAVE INHERENT "
             "LIMITATIONS (CFTC Rule 4.41).", ha="center", fontsize=7.5, color="#555")
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    if path:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def chart_eras_costs(res: dict, path: str | Path | None = None):
    import matplotlib.pyplot as plt

    plt.rcParams.update(STYLE)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1.5, 1, 1.2]})

    ax = axes[0]
    b5 = res["books"][5].loc[CAUSAL_START:].dropna()
    lab = res["causal_labels"]
    stress_only = (b5["gross"] * (lab.reindex(b5.index) == "stressed"))
    ax.plot(b5["gross"].cumsum() * 100, color="black", lw=1.1, label="5d reversal, gross")
    ax.plot((b5["gross"] - 5e-4 * b5["turnover"]).cumsum() * 100, color="#E45756", lw=1.1,
            label="5d reversal, net 5 bps")
    ax.plot(stress_only.cumsum() * 100, color="#4C78A8", lw=1.1,
            label="stressed days only (causal), gross")
    for _, s, e in ERAS:
        if s in ("2008-01-01", "2020-01-01"):
            ax.axvspan(pd.Timestamp(s), pd.Timestamp(e), color="#E45756", alpha=0.06)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_ylabel("cumulative return, % of gross notional (sum)")
    ax.set_title("5-day reversal, 2002-2026 (causal sample)", fontsize=10)
    ax.legend(fontsize=8, loc="lower left")

    ax = axes[1]
    er = res["eras"]
    colors = ["#E45756" if v < 0 else "#54A24B" for v in er["sharpe"]]
    ax.barh(er.index[::-1], er["sharpe"][::-1], color=colors[::-1])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("annualized Sharpe, gross")
    ax.set_title("5-day reversal by stress era", fontsize=10)

    ax = axes[2]
    c = res["costs"][res["costs"]["lookback"] == 5].set_index("variant")
    cols = ["sharpe_gross", "sharpe_net_2bps", "sharpe_net_5bps", "sharpe_net_regime_2/5/10"]
    labels = ["gross", "2 bps", "5 bps", "2/5/10 bps\nby regime"]
    x = np.arange(len(cols))
    pal = ["#4C78A8", "#9ECAE9", "#E45756", "#FF9D98"]
    for k, v in enumerate(c.index):
        ax.bar(x + (k - 1.5) * 0.2, c.loc[v, cols], 0.2, color=pal[k], label=v)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x, labels)
    ax.set_ylabel("annualized Sharpe")
    ax.set_title("5-day reversal net of costs, 2002-2026", fontsize=10)
    top = np.nanmax(c.loc[:, cols].to_numpy())
    ax.set_ylim(top=top + 0.35)
    ax.legend(fontsize=7.5, loc="upper center", ncol=2)
    fig.text(0.5, -0.02, "Hypothetical results; costs = bps x dollars traded (flat, or 2/5/10 bps by causal regime). "
             "HYPOTHETICAL RESULTS HAVE INHERENT LIMITATIONS (CFTC Rule 4.41).",
             ha="center", fontsize=7.5, color="#555")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def write_outputs(res: dict, out_dir: str | Path) -> None:
    """Write results/*.csv, results/data_manifest.json and charts/*.png from one run."""
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    (out_dir / "charts").mkdir(exist_ok=True)
    (out_dir / "results").mkdir(exist_ok=True)
    for key in ("unconditional", "regime", "same_window", "concentration", "eras", "costs"):
        res[key].to_csv(out_dir / "results" / f"{key}.csv")
    (out_dir / "results" / "data_manifest.json").write_text(
        json.dumps({**res["manifest"], "schemes": res["schemes"]}, indent=2) + "\n")
    for fn, name in ((chart_regimes, "sharpe_by_regime_scheme.png"),
                     (chart_eras_costs, "eras_and_costs.png")):
        plt.close(fn(res, out_dir / "charts" / name))


# ---------------------------------------------------------------- CLI


def main() -> None:
    here = Path(__file__).resolve().parent
    res = run_all(download_prices())
    write_outputs(res, here)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    log = logging.getLogger("run_study")
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        log.info("%s", json.dumps(res["manifest"], indent=2))
        log.info("\n%s", res["unconditional"].round(3))
        log.info("\n%s", res["eras"].round(2))


if __name__ == "__main__":
    main()
