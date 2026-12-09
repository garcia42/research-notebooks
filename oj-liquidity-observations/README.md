# ICE Orange Juice (`OJ=F`) Public Liquidity Profile

Reproducible empirical snapshot of **front-month ICE FCOJ-A (`OJ=F`) daily and hourly contract volume** and intraday bar ranges using **free public Yahoo Finance data** (`2025-12-09` to `2026-12-08`, pinned to the last completed US session).

![ICE Orange Juice Public Liquidity Profile](oj_liquidity_profile.png)

## Key Observations

ICE FCOJ-A (`15,000 lbs`, `$150` per cent/lb, `$7.50` per `0.05`-cent tick) is one of the thinnest listed US futures markets:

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
- **Thin-bar share:** **`37 / 209` (`17.7%`)** of active hourly bars (`29.8%` across all `245` bars including zero-volume closing bars) traded **under `100` contracts**; median single-hour High–Low range was **`$337.50`**.

| Hour Start (ET) | Active / Total Bars | P25 Vol | Median Vol | Mean Vol | P75 Vol | Median Bar H–L (USD) |
|---|---:|---:|---:|---:|---:|---:|
| `08:00` | `40 / 40` | `107.8` | `164.5` | `201.3` | `200.0` | `$468.75` |
| `09:00` | `41 / 41` | `95.0` | `166.0` | `179.0` | `245.0` | `$382.50` |
| `10:00` | `41 / 41` | `165.0` | `208.0` | `224.9` | `277.0` | `$375.00` |
| `11:00` | `41 / 41` | `124.0` | `165.0` | `197.2` | `236.0` | `$345.00` |
| `12:00` | `41 / 41` | `90.0` | `124.0` | `151.0` | `176.0` | `$210.00` |
| `13:00`* | `5 / 41` | `130.0` | `149.0` | `198.4` | `287.0` | `$150.00` |

*\*Note on `13:00 ET`: ICE FCOJ regular hours close at `14:00 ET`; Yahoo Finance reports `volume = 0` on `36` of `41` `13:00 ET` bars in this window (while `08:00–12:00 ET` are `204 / 204` non-zero).*

## Methodology & Data Caveats

- **Free public source only:** Fetches Yahoo Finance continuous front-month `OJ=F` live via `build_oj_liquidity.py`; raw Yahoo OHLCV is not redistributed in git.
- **No overnight-gap statistics:** Yahoo's continuous `OJ=F` series is unadjusted across front-month contract rolls, so overnight open-to-prior-close gaps include roll jumps. Only same-bar volume and same-bar High–Low ranges are reported.
- **Continuous-contract feed caveats:** Yahoo's `OJ=F` volume reflects front-month activity only (not total open interest or back-month volume) and includes occasional zero-volume / low-volume roll-transition rows (`22/251` daily rows had `volume = 0` and are excluded from active-session quantiles).
- **Hourly window retention:** Yahoo Finance serves `1h` bars over a rolling ~60-day window; pass `--local-csv-dir` for offline reproduction once `2026-10-12` ages out of Yahoo's rolling window.

## Reproduce

```bash
python3 oj-liquidity-observations/build_oj_liquidity.py
```

Only standard Python libraries (`pandas`, `numpy`, `matplotlib`) — no API keys and no proprietary datasets.

---

*For informational and research discussion purposes only; nothing here is investment advice.*
