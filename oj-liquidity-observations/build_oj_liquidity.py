#!/usr/bin/env python3
"""Fetch public Yahoo Finance OJ=F volume/range data and render oj_liquidity_profile.png.

Raw OHLCV is fetched live (or read via --local-csv-dir) and not redistributed in git.
End date is pinned to the last completed US session (2026-12-08) for reproducibility.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT_PNG = HERE / "oj_liquidity_profile.png"

SYMBOL = "OJ=F"
MULTIPLIER_USD = 150.0  # ICE FCOJ-A: 15,000 lbs, $150 per cent/lb ($7.50 per 0.05-cent tick)
DAILY_START = dt.date(2025, 12, 9)
END_DATE = dt.date(2026, 12, 8)  # Last completed US session
HOURLY_START = dt.date(2026, 10, 12)  # Completed hourly window inside provider retention
DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _parse_et_timestamps(raw: pd.Series, *, is_daily: bool) -> tuple[pd.Series, pd.Series]:
    """Parse per-row ISO-8601 tz-aware timestamps (and YYYY-MM-DD dates for daily CSVs) without UTC day-shift."""
    et_tz = pd.Timestamp("2026-01-01", tz="America/New_York").tz
    parsed: list[pd.Timestamp] = []
    dates: list[dt.date] = []
    for val in raw:
        if isinstance(val, (pd.Timestamp, dt.datetime)):
            ts = pd.Timestamp(val)
            if ts.tzinfo is None:
                raise ValueError(f"Naive timestamp not allowed (expected timezone-aware ISO-8601): {val!r}")
            ts_et = ts.tz_convert(et_tz)
            parsed.append(ts_et)
            dates.append(ts_et.date())
            continue
        s = str(val).strip()
        if is_daily and DATE_ONLY_RE.match(s):
            d = dt.date.fromisoformat(s)
            ts_et = pd.Timestamp(dt.datetime(d.year, d.month, d.day), tz=et_tz)
            parsed.append(ts_et)
            dates.append(d)
            continue
        iso = s[:-1] + "+00:00" if s.endswith("Z") else s
        try:
            py_dt = dt.datetime.fromisoformat(iso)
        except ValueError as exc:
            raise ValueError(f"Invalid timestamp {val!r}: expected ISO-8601 with timezone") from exc
        if py_dt.tzinfo is None:
            raise ValueError(f"Naive timestamp not allowed (expected timezone-aware ISO-8601): {val!r}")
        ts_et = pd.Timestamp(py_dt).tz_convert(et_tz)
        parsed.append(ts_et)
        dates.append(ts_et.date())
    return pd.Series(parsed, index=raw.index), pd.Series(dates, index=raw.index)


def _normalize_window(df: pd.DataFrame, start: dt.date, end_inclusive: dt.date, *, is_daily: bool) -> pd.DataFrame:
    required = ["dt_et", "open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {missing}")
    out = df[required].dropna().copy()
    out["dt_et"], out["date_et"] = _parse_et_timestamps(out["dt_et"], is_daily=is_daily)
    for col in ("open", "high", "low", "close"):
        out[col] = pd.to_numeric(out[col], errors="raise")
    vol_num = pd.to_numeric(out["volume"], errors="raise")
    if not np.isfinite(vol_num).all() or (vol_num < 0).any() or (vol_num % 1 != 0).any():
        raise ValueError("Volume must contain finite, non-negative whole contract counts")
    out["volume"] = vol_num.astype(int)
    # Deduplicate before stable sort so later input rows deterministically win on identical timestamps
    out = out.drop_duplicates(subset=["dt_et"], keep="last").sort_values("dt_et", kind="mergesort")
    out = out[(out["date_et"] >= start) & (out["date_et"] <= end_inclusive)].copy()
    return out


def _fetch_yahoo_chart(symbol: str, interval: str, start: dt.date, end_inclusive: dt.date) -> pd.DataFrame:
    p1 = int(dt.datetime(start.year, start.month, start.day, tzinfo=dt.timezone.utc).timestamp())
    end_excl = end_inclusive + dt.timedelta(days=2)  # pad for UTC/ET offset; filtered strictly in _normalize_window
    p2 = int(dt.datetime(end_excl.year, end_excl.month, end_excl.day, tzinfo=dt.timezone.utc).timestamp())
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?period1={p1}&period2={p2}&interval={interval}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    results = (payload.get("chart") or {}).get("result") or []
    if not results or not results[0].get("timestamp"):
        raise RuntimeError(f"Yahoo Finance returned empty chart data for {symbol} ({interval})")
    res = results[0]
    q = res["indicators"]["quote"][0]
    raw = pd.DataFrame({
        "dt_et": pd.to_datetime(res["timestamp"], unit="s", utc=True).tz_convert("America/New_York"),
        "open": q["open"],
        "high": q["high"],
        "low": q["low"],
        "close": q["close"],
        "volume": q["volume"],
    })
    return _normalize_window(raw, start, end_inclusive, is_daily=(interval == "1d"))


def load_data(local_csv_dir: Path | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    if local_csv_dir is not None:
        daily_raw = pd.read_csv(local_csv_dir / "oj_daily.csv")
        hourly_raw = pd.read_csv(local_csv_dir / "oj_hourly.csv")
        daily = _normalize_window(daily_raw, DAILY_START, END_DATE, is_daily=True)
        hourly = _normalize_window(hourly_raw, HOURLY_START, END_DATE, is_daily=False)
        return daily, hourly
    daily = _fetch_yahoo_chart(SYMBOL, "1d", DAILY_START, END_DATE)
    hourly = _fetch_yahoo_chart(SYMBOL, "1h", HOURLY_START, END_DATE)
    return daily, hourly


def build_chart(daily: pd.DataFrame, hourly: pd.DataFrame, out_path: Path) -> dict:
    # Daily stats: report both all returned sessions and active (volume > 0) sessions
    n_daily_all = len(daily)
    d_act = daily[daily["volume"] > 0].copy()
    n_daily_act = len(d_act)
    n_daily_zero = n_daily_all - n_daily_act
    if n_daily_act == 0:
        raise RuntimeError("No active daily OJ=F sessions returned")
    if d_act["date_et"].min() != DAILY_START or d_act["date_et"].max() != END_DATE:
        raise RuntimeError(
            f"Daily window incomplete: got {d_act['date_et'].min()}..{d_act['date_et'].max()}, "
            f"expected {DAILY_START}..{END_DATE}. Use --local-csv-dir to replay the pinned window."
        )

    d_act["hl_usd"] = (d_act["high"] - d_act["low"]) * MULTIPLIER_USD
    d_med = float(d_act["volume"].median())
    d_mean = float(d_act["volume"].mean())
    d_p10 = float(d_act["volume"].quantile(0.10))
    d_p25 = float(d_act["volume"].quantile(0.25))
    d_p75 = float(d_act["volume"].quantile(0.75))
    d_p90 = float(d_act["volume"].quantile(0.90))
    n_lt_1000 = int((d_act["volume"] < 1000).sum())
    n_lt_500 = int((d_act["volume"] < 500).sum())
    pct_lt_1000 = 100.0 * n_lt_1000 / n_daily_act
    pct_lt_500 = 100.0 * n_lt_500 / n_daily_act

    # Hourly stats (US session hours 08:00-13:59 ET)
    h_us = hourly[hourly["dt_et"].dt.hour.between(8, 13)].copy()
    n_hourly_all = len(h_us)
    h_act = h_us[h_us["volume"] > 0].copy()
    n_hourly_zero = n_hourly_all - len(h_act)
    if h_act.empty:
        raise RuntimeError("No active hourly OJ=F bars returned")
    if h_act["date_et"].min() != HOURLY_START or h_act["date_et"].max() != END_DATE:
        raise RuntimeError(
            f"Hourly window incomplete: got {h_act['date_et'].min()}..{h_act['date_et'].max()}, "
            f"expected {HOURLY_START}..{END_DATE}. Use --local-csv-dir to replay the pinned window."
        )
    h_act["hour_et"] = h_act["dt_et"].dt.hour
    h_act["hl_usd"] = (h_act["high"] - h_act["low"]) * MULTIPLIER_USD

    hourly_rows = []
    for hr, grp in h_act.groupby("hour_et"):
        hourly_rows.append({
            "hour_et": int(hr),
            "n_active": int(len(grp)),
            "n_total": int((h_us["dt_et"].dt.hour == hr).sum()),
            "p25_vol": float(grp["volume"].quantile(0.25)),
            "med_vol": float(grp["volume"].median()),
            "mean_vol": float(grp["volume"].mean()),
            "p75_vol": float(grp["volume"].quantile(0.75)),
            "med_hl_usd": float(grp["hl_usd"].median()),
        })

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.8,
        "grid.color": "#e2e8f0",
        "grid.linewidth": 0.7,
    })

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.4, 5.5), dpi=180, gridspec_kw={"width_ratios": [1.25, 1.0]}
    )
    fig.patch.set_facecolor("#ffffff")

    # Left panel: Daily volume distribution (active sessions); axis spans full bin range (zero hidden tail)
    max_edge = max(2600, int(d_act["volume"].max() // 100 + 2) * 100)
    bin_edges = np.arange(0, max_edge + 1, 100)
    counts, edges = np.histogram(d_act["volume"], bins=bin_edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bar_colors = ["#1e3a5f" if c < 1000 else "#94a3b8" for c in centers]

    ax1.bar(centers, counts, width=84, color=bar_colors, edgecolor="#ffffff", linewidth=0.5, zorder=3)
    ax1.axvline(d_med, color="#0f766e", linestyle="-", linewidth=2.0, zorder=4)
    ax1.axvline(1000, color="#dc2626", linestyle="--", linewidth=1.8, zorder=4)

    ymax1 = max(counts) * 1.38
    ax1.set_ylim(0, ymax1)
    ax1.set_xlim(0, edges[-1])
    ax1.grid(axis="y", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax1.text(
        d_med - 35, ymax1 * 0.93,
        f"Median\n{d_med:.0f}/day",
        ha="right", va="top", fontsize=8.5, fontweight="bold", color="#0f766e",
        bbox={"boxstyle": "round,pad=0.2", "fc": "#ffffff", "ec": "none", "alpha": 0.85},
    )
    ax1.annotate(
        f"1,000 contracts/day\n({n_lt_1000}/{n_daily_act} active days = {pct_lt_1000:.1f}% below;\n{n_lt_500}/{n_daily_act} = {pct_lt_500:.1f}% below 500)",
        xy=(1000, ymax1 * 0.78),
        xytext=(1120, ymax1 * 0.82),
        fontsize=8.3,
        fontweight="bold",
        color="#b91c1c",
        arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.1},
        bbox={"boxstyle": "round,pad=0.3", "fc": "#fef2f2", "ec": "#fecaca", "lw": 0.8},
        zorder=5,
    )
    ax1.set_title(
        f"Daily Front-Month Volume ({n_daily_act} Active Sessions)",
        fontsize=11.3, fontweight="bold", pad=10, color="#0f172a",
    )
    ax1.set_xlabel("Reported Daily Contracts Traded (Yahoo Finance OJ=F; excludes 0-vol days)", fontsize=9.0, color="#334155")
    ax1.set_ylabel("Number of Trading Days", fontsize=9.2, color="#334155")

    # Right panel: Hourly volume by US session hour (ET)
    xs = np.arange(len(hourly_rows))
    xlabels = [
        f"{r['hour_et']:02d}:00\n(n={r['n_active']}/{r['n_total']})" if r["n_active"] < r["n_total"] else f"{r['hour_et']:02d}:00\n(n={r['n_active']})"
        for r in hourly_rows
    ]
    meds = np.array([r["med_vol"] for r in hourly_rows])
    means = np.array([r["mean_vol"] for r in hourly_rows])
    p25s = np.array([r["p25_vol"] for r in hourly_rows])
    p75s = np.array([r["p75_vol"] for r in hourly_rows])

    ax2.bar(xs, p75s - p25s, bottom=p25s, width=0.46, color="#cbd5e1", alpha=0.88, label="IQR (P25–P75)", zorder=2)
    ax2.plot(xs, meds, marker="o", markersize=6.5, linewidth=2.2, color="#0f766e", label="Median contracts/hr", zorder=4)
    ax2.plot(xs, means, marker="s", markersize=5.2, linewidth=1.7, linestyle="--", color="#d97706", label="Mean contracts/hr", zorder=4)

    ymax2 = max(p75s.max(), means.max()) * 1.42
    for i, m in enumerate(meds):
        lbl = f"{m:.1f}" if abs(m - round(m)) > 1e-6 else f"{m:.0f}"
        # Anchor median label directly below the teal median dot so it is never confused with the P75 bar top
        ax2.text(
            i, m - ymax2 * 0.045, lbl,
            ha="center", va="top", fontsize=8.2, fontweight="bold", color="#0f766e",
            bbox={"boxstyle": "round,pad=0.15", "fc": "#ffffff", "ec": "none", "alpha": 0.85},
            zorder=5,
        )

    ax2.set_xticks(xs)
    ax2.set_xticklabels(xlabels, fontsize=8.5)
    ax2.set_ylim(0, ymax2)
    ax2.grid(axis="y", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title(
        f"Hourly Volume by US Session Hour ({len(h_act)} Active Bars)",
        fontsize=11.3, fontweight="bold", pad=10, color="#0f172a",
    )
    ax2.set_xlabel(f"Hour Start (Eastern Time, {h_act['date_et'].min()} to {h_act['date_et'].max()})", fontsize=9.0, color="#334155")
    ax2.set_ylabel("Contracts Traded per Hourly Bar", fontsize=9.2, color="#334155")
    ax2.legend(loc="upper center", ncol=2, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0", fontsize=8.0)

    fig.suptitle(
        f"ICE Orange Juice (FCOJ-A / OJ=F) Public Liquidity Profile  |  "
        f"{d_act['date_et'].min()} to {d_act['date_et'].max()} (Yahoo Finance)",
        fontsize=12.4, fontweight="bold", color="#0f172a", y=0.98,
    )
    hr13 = next((r for r in hourly_rows if r["hour_et"] == 13), None)
    hr13_note = f" (13:00 ET conditional on n={hr13['n_active']}/{hr13['n_total']})" if hr13 else ""
    fig.text(
        0.5, 0.012,
        f"Source: public Yahoo Finance continuous front-month OJ=F (ICE FCOJ-A, 15,000 lbs, $150 per cent/lb). "
        f"Daily panel excludes {n_daily_zero}/{n_daily_all} zero-volume rows; hourly panel excludes {n_hourly_zero}/{n_hourly_all} zero-volume bars{hr13_note}. Informational only.",
        ha="center", fontsize=7.6, color="#64748b", parse_math=False,
    )

    plt.tight_layout(rect=(0, 0.045, 1, 0.93))
    fig.savefig(out_path, dpi=180)
    plt.close(fig)

    summary = {
        "daily_span": [str(d_act["date_et"].min()), str(d_act["date_et"].max())],
        "daily_total_rows": n_daily_all,
        "daily_zero_vol_rows": n_daily_zero,
        "daily_active_days": n_daily_act,
        "daily_vol": {"p10": d_p10, "p25": d_p25, "median": d_med, "mean": d_mean, "p75": d_p75, "p90": d_p90, "max": int(d_act["volume"].max())},
        "daily_lt_1000": [n_lt_1000, round(pct_lt_1000, 1)],
        "daily_lt_500": [n_lt_500, round(pct_lt_500, 1)],
        "daily_hl_usd": {
            "median": round(float(d_act["hl_usd"].median()), 2),
            "mean": round(float(d_act["hl_usd"].mean()), 2),
            "p90": round(float(d_act["hl_usd"].quantile(0.90)), 2),
        },
        "hourly_span": [str(h_act["date_et"].min()), str(h_act["date_et"].max())],
        "hourly_total_bars": n_hourly_all,
        "hourly_zero_vol_bars": n_hourly_zero,
        "hourly_active_bars": len(h_act),
        "hourly_active_vol": {
            "p10": round(float(h_act["volume"].quantile(0.10)), 1),
            "p25": round(float(h_act["volume"].quantile(0.25)), 1),
            "median": round(float(h_act["volume"].median()), 1),
            "mean": round(float(h_act["volume"].mean()), 1),
            "p75": round(float(h_act["volume"].quantile(0.75)), 1),
            "p90": round(float(h_act["volume"].quantile(0.90)), 1),
            "pct_lt_100_all_bars": round(float((h_us["volume"] < 100).mean() * 100), 1),
            "pct_lt_100_active_bars": round(float((h_act["volume"] < 100).mean() * 100), 1),
            "n_lt_100_active": int((h_act["volume"] < 100).sum()),
        },
        "hourly_hl_usd_median": round(float(h_act["hl_usd"].median()), 2),
        "hourly_by_hour": hourly_rows,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Offline CSV schema for --local-csv-dir: oj_daily.csv & oj_hourly.csv with columns dt_et,open,high,low,close,volume (ISO-8601 tz-aware timestamps; YYYY-MM-DD also accepted for oj_daily.csv).",
    )
    parser.add_argument("--local-csv-dir", type=Path, default=None, help="Optional offline dir containing oj_daily.csv & oj_hourly.csv")
    args = parser.parse_args()
    daily, hourly = load_data(args.local_csv_dir)
    summary = build_chart(daily, hourly, OUT_PNG)
    print(json.dumps(summary, indent=2))
    print(f"Wrote {OUT_PNG} ({OUT_PNG.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
