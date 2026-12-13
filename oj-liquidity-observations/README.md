# ICE Orange Juice (`OJ=F`) Public Liquidity Profile

Reproducible empirical snapshot of **front-month ICE FCOJ-A (`OJ=F`) daily and hourly contract volume** and same-bar intraday ranges using **free public Yahoo Finance data** (`2025-12-09` to `2026-12-08`, pinned to the last completed US session).

![ICE Orange Juice Public Liquidity Profile](oj_liquidity_profile.png)

## Key Observations

Contract specifications for ICE FCOJ-A: `15,000 lbs`, **`$150` per cent/lb**, `$7.50` per `0.05`-cent tick, regular trading hours `08:00–14:00 ET`.

### 1. Daily Volume & Intraday Range (`2025-12-09` to `2026-12-08`)

Across `251` returned Yahoo Finance `OJ=F` daily rows (`22` zero-volume feed rows excluded; **`229` active sessions** with `volume > 0`):

| Metric | Value (Active Sessions, `n = 229`) |
|---|---:|
| P10 daily volume | `158` contracts |
| P25 daily volume | `484` contracts |
| **Median daily volume** | **`799` contracts** |
| **Mean daily volume** | **`810` contracts** |
| P75 daily volume | `1,097` contracts |
| P90 daily volume | `1,448` contracts |
| Max daily volume | `2,426` contracts |
| Active days `< 1,000` contracts | **`159 / 229` (`69.4%`)** |
| Active days `< 500` contracts | **`59 / 229` (`25.8%`)** |
| Median daily High–Low range (`× $150`) | **`$1,260`** (`8.40` ¢/lb) |
| Mean / P90 daily High–Low range | **`$1,380`** / **`$2,318`** |

### 2. Hourly Volume by US Session Hour (`2026-10-12` to `2026-12-08`, Eastern Time)

Across `245` returned US-session (`08:00–13:59 ET`) hourly bars (`36` zero-volume bars, all in the `13:00 ET` closing hour; **`209` active hourly bars** with `volume > 0`):

- **Overall active hourly bars (`n = 209`):** Median **`165`** contracts/hr, Mean **`190.8`** contracts/hr, IQR **`113–237`**, P10 **`76`**.
- **Thin-bar share:** **`37 / 209` (`17.7%`)** of active hourly bars (`29.8%` across all `245` returned bars including zero-volume closing bars) **reported fewer than `100` contracts**; median single-hour High–Low range was **`$337.50`**.

| Hour Start (ET) | Active / Total Bars | P25 Vol | Median Vol | Mean Vol | P75 Vol | Median Bar H–L (USD) |
|---|---:|---:|---:|---:|---:|---:|
| `08:00` | `40 / 40` | `107.8` | `164.5` | `201.3` | `200.0` | `$468.75` |
| `09:00` | `41 / 41` | `95.0` | `166.0` | `179.0` | `245.0` | `$382.50` |
| `10:00` | `41 / 41` | `165.0` | `208.0` | `224.9` | `277.0` | `$375.00` |
| `11:00` | `41 / 41` | `124.0` | `165.0` | `197.2` | `236.0` | `$345.00` |
| `12:00` | `41 / 41` | `90.0` | `124.0` | `151.0` | `176.0` | `$210.00` |
| `13:00`* | `5 / 41` | `130.0` | `149.0` | `198.4` | `287.0` | `$150.00` |

*\*Conditional on the `5` positive-volume bars in Yahoo's feed: ICE FCOJ regular hours close at `14:00 ET`, and `36` of `41` `13:00 ET` bars reported `volume = 0` (whereas `08:00–12:00 ET` were `204 / 204` non-zero).*

## Methodology & Data Caveats

- **Public data source & offline hook:** Fetches public Yahoo Finance `OJ=F` live via `build_oj_liquidity.py` (matching the other studies in this repository) or reads user-supplied CSVs via `--local-csv-dir`. Raw OHLCV is not redistributed in git.
- **No overnight-gap statistics:** Only same-bar volume and same-bar High–Low ranges are computed, avoiding any potential front-month contract-roll discontinuities between prior close and next open.
- **Continuous-contract feed caveats:** `OJ=F` reflects a single continuous front-month feed rather than contract-by-contract exchange totals or total open interest. The `18`-day `0–100` contract spike in the daily histogram may include delivery-period or late-roll stub sessions (ICE FCOJ has 6 expirations/year) after active trading has migrated to the next contract month, which can lower left-tail quantiles (`P10`) and raise the `< 500` share (the `22` zero-volume rows are excluded from active-session statistics).
- **Hourly window retention:** Public `1h` history retention is provider-dependent; if the pinned `2026-10-12` start date ages out of Yahoo's rolling window, `build_oj_liquidity.py` fails fast rather than silently truncating, and supports offline replay via `--local-csv-dir`.

## Reproduce

```bash
python3 oj-liquidity-observations/build_oj_liquidity.py
```

For offline replay, pass `--local-csv-dir <DIR>` containing `oj_daily.csv` and `oj_hourly.csv` with columns `dt_et,open,high,low,close,volume` (ISO-8601 timezone-aware timestamps, e.g. `2026-10-12T08:00:00-04:00`; `YYYY-MM-DD` date strings are also accepted for `oj_daily.csv`). Both live and offline paths apply the exact same `[2025-12-09, 2026-12-08]` / `[2026-10-12, 2026-12-08]` Eastern-time date bounds.

Only standard Python libraries (`pandas`, `numpy`, `matplotlib`) — no API keys and no proprietary datasets.

*Optional research updates: all code and data remain free without signup; subscribe to [Plaintape on Substack](https://plaintape.substack.com) for email notices on new studies.*

---

*For informational and research discussion purposes only; nothing here is investment advice.*
