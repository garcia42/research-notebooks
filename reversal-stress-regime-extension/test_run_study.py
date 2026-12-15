"""Unit tests for run_study.py: look-ahead hygiene, turnover math, causal cut-offs.

Synthetic data only (no network). Run: python -m pytest test_run_study.py -q
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import run_study as rs

HERE = Path(__file__).resolve().parent
COLS = rs.SECTORS + [rs.MARKET]


def synth_prices(n=400, seed=0, start="2000-01-03"):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=n)
    r = rng.normal(0.0003, 0.012, size=(n, len(COLS)))
    return pd.DataFrame(100 * np.cumprod(1 + r, axis=0), index=idx, columns=COLS)


# ------------------------------------------------------------- weights


def test_weights_dollar_neutral_gross_one_and_long_losers():
    p = synth_prices()
    for L in rs.LOOKBACKS:
        w = rs.reversal_weights(p, L)
        assert w.iloc[:L].isna().all().all()
        valid = w.dropna()
        assert len(valid) == len(p) - L
        np.testing.assert_allclose(valid.sum(axis=1), 0.0, atol=1e-12)
        np.testing.assert_allclose(valid.abs().sum(axis=1), 1.0, atol=1e-12)
        sig = (p[rs.SECTORS] / p[rs.SECTORS].shift(L) - 1).loc[valid.index]
        # biggest loser gets the biggest long, biggest winner the biggest short
        assert (valid.idxmax(axis=1) == sig.idxmin(axis=1)).all()
        assert (valid.idxmin(axis=1) == sig.idxmax(axis=1)).all()


def test_weights_exact_values_for_nine_assets():
    # ranks 1..9 -> demeaned -4..4, sum|d| = 20 -> w = -d/20
    idx = pd.bdate_range("2020-01-01", periods=2)
    p = pd.DataFrame(100.0, index=idx, columns=COLS)
    p.iloc[1, :9] = 100 * (1 + np.arange(9) / 100)  # XLB worst ... XLY best
    w = rs.reversal_weights(p, 1).iloc[1]
    np.testing.assert_allclose(w.to_numpy(), -(np.arange(9) - 4) / 20)


def test_weights_ties_use_average_rank_and_all_tied_is_nan():
    idx = pd.bdate_range("2020-01-01", periods=3)
    p = pd.DataFrame(100.0, index=idx, columns=COLS)
    p.iloc[1:, 0] = 99.0  # day 1: one loser, eight tied winners; day 2: all flat
    w = rs.reversal_weights(p, 1)
    assert w.iloc[2].isna().all()  # day 2: every return is 0 -> no cross-section
    row = w.iloc[1]
    np.testing.assert_allclose(row.sum(), 0, atol=1e-12)
    np.testing.assert_allclose(row.abs().sum(), 1, atol=1e-12)
    assert row["XLB"] == pytest.approx(0.5)
    assert np.allclose(row.iloc[1:], -0.5 / 8)


# ------------------------------------------------------------- no look-ahead


def test_signal_vol_and_cutoffs_ignore_the_future():
    p = synth_prices(n=900)
    T = 600
    q = p.copy()
    q.iloc[T + 1:] *= np.linspace(0.3, 3.0, len(q) - T - 1)[:, None]  # rewrite the future
    for L in rs.LOOKBACKS:
        pd.testing.assert_frame_equal(rs.reversal_weights(p, L).iloc[: T + 1],
                                      rs.reversal_weights(q, L).iloc[: T + 1])
    vp, vq = rs.market_vol(p), rs.market_vol(q)
    pd.testing.assert_series_equal(vp.iloc[: T + 1], vq.iloc[: T + 1])
    pd.testing.assert_frame_equal(rs.expanding_cutoffs(vp).iloc[: T + 2],
                                  rs.expanding_cutoffs(vq).iloc[: T + 2])
    pd.testing.assert_frame_equal(rs.rolling_cutoffs(vp, 300, 100).iloc[: T + 2],
                                  rs.rolling_cutoffs(vq, 300, 100).iloc[: T + 2])


def test_vol_is_trailing_21_returns_ending_at_t():
    p = synth_prices(n=120)
    v = rs.market_vol(p)
    r = p[rs.MARKET].pct_change().to_numpy()
    assert v.iloc[:21].isna().all() and not np.isnan(v.iloc[21])
    for t in (21, 50, 119):
        expect = np.std(r[t - 20: t + 1], ddof=1) * np.sqrt(252)
        assert v.iloc[t] == pytest.approx(expect, rel=1e-12)


def test_causal_cutoffs_exclude_today_and_match_past_quantiles():
    rng = np.random.default_rng(3)
    vol = pd.Series(rng.uniform(0.05, 0.4, 800), index=pd.bdate_range("2000-01-03", periods=800))
    exp = rs.expanding_cutoffs(vol)
    rol = rs.rolling_cutoffs(vol, window=250, min_periods=100)
    for t in (5, 100, 400, 799):
        past = vol.iloc[:t]
        assert exp["lo"].iloc[t] == pytest.approx(past.quantile(1 / 3))
        assert exp["hi"].iloc[t] == pytest.approx(past.quantile(2 / 3))
    assert rol.iloc[:100].isna().all().all() and rol.iloc[100].notna().all()
    for t in (100, 250, 251, 799):
        past = vol.iloc[max(0, t - 250): t]
        assert rol["lo"].iloc[t] == pytest.approx(past.quantile(1 / 3))
        assert rol["hi"].iloc[t] == pytest.approx(past.quantile(2 / 3))
    # moving today's vol cannot move today's cut-off
    bumped = vol.copy()
    bumped.iloc[400] = 9.9
    assert rs.expanding_cutoffs(bumped).iloc[400].equals(exp.iloc[400])
    assert rs.rolling_cutoffs(bumped, 250, 100).iloc[400].equals(rol.iloc[400])


def test_classify_boundaries_and_nan():
    vol = pd.Series([0.05, 0.10, 0.12, 0.15, 0.20, np.nan])
    lab = rs.classify(vol, 0.10, 0.15)
    assert lab.tolist()[:5] == ["calm", "mid", "mid", "mid", "stressed"]
    assert pd.isna(lab.iloc[5])
    lo = pd.Series([np.nan, 0.1, 0.1, 0.1, 0.1, 0.1])
    assert pd.isna(rs.classify(vol, lo, lo + 0.05).iloc[0])


def test_schemes_windows_and_frozen_train_cutoffs():
    n = 6900
    idx = pd.bdate_range("2000-01-03", periods=n)
    rng = np.random.default_rng(5)
    vol = pd.Series(rng.uniform(0.05, 0.4, n), index=idx)
    vol.iloc[:21] = np.nan
    sch = rs.regime_schemes(vol)
    train_lo, train_hi = vol.loc[:"2014-12-31"].quantile([1 / 3, 2 / 3])
    lab_e = sch["e train 2000-14 -> test 2015-26"][0]
    assert lab_e.loc[:"2014-12-31"].isna().all()
    expect = rs.classify(vol, train_lo, train_hi).loc["2015-01-01":]
    pd.testing.assert_series_equal(lab_e.loc["2015-01-01":], expect, check_names=False)
    # post-2014 vol cannot move the frozen cut-offs
    vol2 = vol.copy()
    vol2.loc["2015-01-01":] *= 3
    lab_e2 = rs.regime_schemes(vol2)["e train 2000-14 -> test 2015-26"][0]
    pd.testing.assert_series_equal(lab_e2.loc["2015-01-01":],
                                   rs.classify(vol2, train_lo, train_hi).loc["2015-01-01":],
                                   check_names=False)
    for k in ("c causal expanding, 2002-26", "d causal rolling 5y, 2002-26"):
        lab = sch[k][0]
        assert lab.loc[:"2001-12-31"].isna().all()
        assert lab.loc["2002-01-01":].notna().all()


# ------------------------------------------------------------- simulation & turnover


def _frames(n=8, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n)
    w = pd.DataFrame(rng.normal(size=(n, 9)), index=idx, columns=rs.SECTORS)
    w = w.sub(w.mean(axis=1), axis=0)
    w = w.div(w.abs().sum(axis=1), axis=0)
    r = pd.DataFrame(rng.normal(0, 0.02, size=(n, 10)), index=idx, columns=COLS)
    return w, r


def test_daily_book_earns_next_day_return_and_lag_earns_t_plus_2():
    w, r = _frames()
    W, R = w.to_numpy(), r[rs.SECTORS].to_numpy()
    out = rs.simulate(w, r)
    lag = rs.simulate(w, r, exec_lag=1)
    for t in range(len(w) - 1):
        assert out["gross"].iloc[t] == pytest.approx(W[t] @ R[t + 1])
    for t in range(len(w) - 2):
        assert lag["gross"].iloc[t] == pytest.approx(W[t] @ R[t + 2])
    assert np.isnan(out["gross"].iloc[-1]) and lag["gross"].iloc[-2:].isna().all()
    # documented: the lagged book's turnover column is the unlagged one (never costed)
    pd.testing.assert_series_equal(out["turnover"], lag["turnover"])


def test_turnover_is_drift_adjusted_change_in_holdings():
    w, r = _frames()
    W, R = w.to_numpy(), r[rs.SECTORS].to_numpy()
    out = rs.simulate(w, r)
    assert out["turnover"].iloc[0] == pytest.approx(1.0)  # opening the gross-1.0 book
    for t in range(1, len(w)):
        expect = np.abs(W[t] - W[t - 1] * (1 + R[t])).sum()
        assert out["turnover"].iloc[t] == pytest.approx(expect)
    # constant targets with zero returns trade nothing after day 0
    w0 = pd.DataFrame(np.tile(W[0], (5, 1)), index=w.index[:5], columns=rs.SECTORS)
    zero = r.iloc[:5] * 0
    assert rs.simulate(w0, zero)["turnover"].iloc[1:].abs().max() == 0


def test_weekly_book_trades_every_fifth_day_and_drifts_between():
    w, r = _frames(n=12)
    W, R = w.to_numpy(), r[rs.SECTORS].to_numpy()
    out = rs.simulate(w, r, rebalance_every=5)
    reb = {0, 5, 10}
    held = None
    for t in range(12):
        if t in reb:
            prev = held * (1 + R[t]) if held is not None else np.zeros(9)
            assert out["turnover"].iloc[t] == pytest.approx(np.abs(W[t] - prev).sum())
            held = W[t].copy()
        else:
            assert out["turnover"].iloc[t] == 0
            held = held * (1 + R[t])
        if t < 11:
            assert out["gross"].iloc[t] == pytest.approx(held @ R[t + 1])


def test_leading_nan_weights_start_flat():
    w, r = _frames()
    w.iloc[:3] = np.nan
    out = rs.simulate(w, r)
    assert out["turnover"].iloc[:3].isna().all() and out["gross"].iloc[:3].isna().all()
    assert out["turnover"].iloc[3] == pytest.approx(1.0)


def test_all_tied_live_day_trades_nothing_and_keeps_its_pnl():
    w, r = _frames()
    w.iloc[4] = np.nan  # e.g. every signal tied on day 4, after the book is live
    out = rs.simulate(w, r)
    assert out["turnover"].iloc[4] == 0.0
    held = w.iloc[3].to_numpy() * (1 + r[rs.SECTORS].iloc[4].to_numpy())
    assert out["gross"].iloc[4] == pytest.approx(held @ r[rs.SECTORS].iloc[5].to_numpy())
    assert len(out.dropna()) == len(out) - 1  # only the last row (no next return) drops


def test_stressed_only_daily_is_flat_off_stress_and_weekly_checks_label_at_rebalance():
    w, r = _frames(n=12)
    lab = pd.Series(["stressed"] + ["calm"] * 4 + ["mid"] * 5 + ["stressed", np.nan],
                    index=w.index, dtype=object)
    sw = rs.stressed_only_weights(w, lab)
    assert (sw.iloc[1:10] == 0).all().all() and sw.iloc[-1].isna().all()
    pd.testing.assert_series_equal(sw.iloc[0], w.iloc[0])
    daily = rs.simulate(sw, r)
    assert (daily["gross"].iloc[1:10] == 0).all()  # flat on every calm/mid day
    weekly = rs.simulate(sw, r, rebalance_every=5)
    # stressed on rebalance day 0, calm on days 1-4: the weekly book keeps its
    # drifted day-0 holdings through the calm days and only flattens on day 5
    assert (weekly["turnover"].iloc[1:5] == 0).all()
    assert (weekly["gross"].iloc[1:5] != 0).all()
    assert weekly["turnover"].iloc[5] > 0 and weekly["gross"].iloc[5] == 0


# ------------------------------------------------------------- stats & pipeline


def test_nw_tstat_lag0_equals_plain_t():
    x = pd.Series(np.random.default_rng(2).normal(0.1, 1, 500))
    plain = x.mean() / (x.std(ddof=0) / np.sqrt(len(x)))
    assert rs.nw_tstat(x, lags=0) == pytest.approx(plain)


def test_nw_diff_tstat_sign_and_lag0_matches_welch_like():
    rng = np.random.default_rng(4)
    a = pd.Series(np.r_[np.ones(300, bool), np.zeros(300, bool)])
    x = pd.Series(np.r_[rng.normal(0.5, 1, 300), rng.normal(0, 1, 300)])
    t = rs.nw_diff_tstat(x, a, ~a, lags=0)
    xa, xb = x[a], x[~a]
    se = np.sqrt(xa.var(ddof=0) / len(xa) + xb.var(ddof=0) / len(xb))
    assert t == pytest.approx((xa.mean() - xb.mean()) / se)
    assert t > 3


def test_nw_diff_tstat_counts_lags_in_trading_days_not_retained_rows():
    rng = np.random.default_rng(5)
    n = 40
    x = pd.Series(rng.normal(0, 1, 3 * n) + np.r_[np.full(n, 0.6), np.zeros(n), np.zeros(n)])
    a = pd.Series(np.r_[np.ones(n, bool), np.zeros(2 * n, bool)])
    b = pd.Series(np.r_[np.zeros(2 * n, bool), np.ones(n, bool)])
    # a and b are 40 trading days apart (> 10 lags), so their scores never
    # overlap: the HAC variance of the difference is the sum of the two
    # blocks' own Newey-West variances.
    xa, xb = x[a], x[b]
    va = (xa.mean() / rs.nw_tstat(xa, lags=10)) ** 2
    vb = (xb.mean() / rs.nw_tstat(xb, lags=10)) ** 2
    expect = (xa.mean() - xb.mean()) / np.sqrt(va + vb)
    assert rs.nw_diff_tstat(x, a, b, lags=10) == pytest.approx(expect)
    # the same through regime_table, with the gap days unlabelled (as when a
    # sub-period such as 2008-09 is excluded): the gap must not be squeezed out
    lab = pd.Series(np.where(a, "stressed", np.where(b, "calm", None)), dtype=object)
    lab[lab.isna()] = np.nan
    tab = rs.regime_table(x, lab)
    assert tab.loc["stressed-calm", "nw_t"] == pytest.approx(expect)
    assert tab.loc["stressed", "n"] == n and tab.loc["calm", "n"] == n


def test_stressed_only_all_tied_calm_day_is_flat():
    w, r = _frames(n=6)
    w.iloc[2] = np.nan  # all signals tied on a calm day
    lab = pd.Series(["stressed", "stressed", "calm", "calm", "stressed", "stressed"],
                    index=w.index, dtype=object)
    so = rs.stressed_only_weights(w, lab)
    assert (so.iloc[2] == 0).all()
    book = rs.simulate(so, r)
    assert book["gross"].iloc[2] == 0.0
    w.iloc[4] = np.nan  # all tied on a stressed day: unknown target, book drifts
    assert rs.stressed_only_weights(w, lab).iloc[4].isna().all()


def test_validate_prices_fails_closed():
    p = synth_prices(n=50)
    bad = p.copy()
    bad.iloc[10, 3] = np.nan
    with pytest.raises(ValueError, match="missing prices"):
        rs.validate_prices(bad)
    with pytest.raises(ValueError, match="missing tickers"):
        rs.validate_prices(p.drop(columns="XLU"))
    with pytest.raises(ValueError, match="increasing"):
        rs.validate_prices(p.iloc[::-1])


def test_run_all_end_to_end_cost_identities():
    p = synth_prices(n=6900, seed=7)
    res = rs.run_all(p)
    assert res["manifest"]["n_missing_values"] == 0
    c = res["costs"]
    np.testing.assert_allclose(c["breakeven_bps"], c["gross_bps_per_dollar_traded"])
    # recompute one net-of-cost Sharpe by hand
    b = res["books"][5].loc[rs.CAUSAL_START:].dropna()
    row = c[(c.lookback == 5) & (c.variant == "daily")].iloc[0]
    assert row["sharpe_net_5bps"] == pytest.approx(rs.sharpe(b["gross"] - 5e-4 * b["turnover"]))
    assert row["sharpe_gross"] == pytest.approx(rs.sharpe(b["gross"]))
    lab = res["causal_labels"]
    reg = res["regime"]
    assert set(reg["scheme"]) == set(rs.regime_schemes(res["vol"]))
    assert len(reg) == 6 * len(rs.LOOKBACKS) * 2
    assert lab.loc[: "2001-12-31"].isna().all()
    # era shares count only classified days
    era0 = res["eras"].iloc[0]
    assert era0["n_unlabelled"] > 0
    x = res["books"][5]["gross"].loc["2000-01-01":"2002-12-31"].dropna()
    blab = rs.regime_schemes(res["vol"])["b IS terciles, 2000-26"][0].reindex(x.index)
    assert era0["stressed_share_%"] == pytest.approx((blab.dropna() == "stressed").mean() * 100)


def test_write_outputs_from_one_run(tmp_path):
    res = rs.run_all(synth_prices(n=1300, seed=3))
    rs.write_outputs(res, tmp_path)
    man = json.loads((tmp_path / "results" / "data_manifest.json").read_text())
    assert man["n_trading_days"] == 1300 and man["schemes"] == res["schemes"]
    for f in ("sharpe_by_regime_scheme.png", "eras_and_costs.png"):
        assert (tmp_path / "charts" / f).stat().st_size > 10_000
    costs = pd.read_csv(tmp_path / "results" / "costs.csv", index_col=0)
    pd.testing.assert_frame_equal(costs, res["costs"], check_dtype=False)  # full precision: prose rounds once


# ------------------------------------------------------------- notebook parity


def test_notebook_embeds_this_library_verbatim():
    nb = json.loads((HERE / "reversal_stress_regime_extension.ipynb").read_text())
    lib = (HERE / "run_study.py").read_text().split("# " + "-" * 64 + " CLI")[0].rstrip()
    cells = ["".join(c["source"]).rstrip() for c in nb["cells"] if c["cell_type"] == "code"]
    assert lib in cells, "notebook library cell drifted from run_study.py"
    blob = json.dumps(nb)
    for private in ("/home/", "/Users/", "C:\\Users\\"):
        assert private not in blob
