# options-backtest-engine

Processes 577GB of raw options data (DiscountOptionsData, 2005-2026) into a compact SQLite database and validates unusual options volume as an alpha signal through a four-phase backtesting framework.

## What It Does

- Extracts daily stock-level aggregates from raw option-level CSVs (~150K rows/day to ~2,500 symbols/day)
- Detects unusual options activity: Vol/OI ratio spikes, call/put imbalances, IV anomalies
- Backtests whether unusual options volume predicts forward equity returns
- Performs conditional L2 analysis across VIX regime, price tier, IV level, call/put skew, and day-of-week
- Cross-signal analysis combining options flow with insider trading clusters (Form 4 data)

## Features

- Year-folder-aware extraction: pass a full year directory, script walks all month subfolders automatically
- Skip-already-processed logic: safe to re-run, completed files are never double-counted
- Compresses 4-50GB/year of raw CSVs into ~100-200MB of aggregates per year
- Full Greeks captured: IV, Delta, Gamma, Vega, Theta, Rho per contract
- Multi-phase architecture: base signal → L2 drill-downs → cross-signal overlay

## Architecture

    options_extract.py             - Raw CSV to SQLite extraction engine (year-by-year, iCloud-compatible)
    options_backtest_engine.py     - Phase 2: base signal validation, Vol/OI vs. forward returns
    options_diagnostic.py          - Data quality checks and coverage analysis
    options_phase3_drilldowns.py   - Phase 3: L2 conditional analysis (VIX, price, IV, call/put skew, day-of-week)
    options_phase4_cross_signal.py - Phase 4: cross-signal overlay with insider buy clusters
    options_signals.db             - Output database (not committed, 3.5GB)

## Database Schema

daily_aggregates table - one row per (date, symbol):
- call_volume, put_volume, total_volume
- call_oi, put_oi, total_oi
- vol_oi_ratio: primary signal (unusual activity detector)
- call_put_vol_ratio: directional sentiment
- avg_iv, max_iv: implied volatility metrics
- underlying_price, num_contracts, num_active

## Current DB Coverage

Years: 2021-2026 | Trading Days: 5,360 | Records: 21.7M | DB Size: 3.5 GB

## Usage

    # Process one full year
    cd options_backtest/
    python3 options_extract.py ../discount_options_data/2006/

    # Prevent sleep during long runs
    caffeinate -i python3 options_extract.py ../discount_options_data/2006/

    # Check database status
    python3 options_extract.py --status

    # Run full backtest (Phase 2)
    python3 options_backtest_engine.py

    # Run L2 drill-downs (Phase 3)
    python3 options_phase3_drilldowns.py

    # Run cross-signal overlay (Phase 4)
    python3 options_phase4_cross_signal.py

## Backtest Results (2021-2026, n=2,521 events)

**Phase 2 — Base signal**

Unusual options volume (Vol/OI spikes) shows consistent negative alpha — stocks with unusual call/put activity underperform SPY over all forward windows. The signal is SHORT-side: elevated options flow precedes price weakness.

| Threshold | N | 20d Alpha | 40d Alpha | t-stat (40d) |
|-----------|---|-----------|-----------|---------------|
| Vol/OI >= 3x | 2,482 | -2.22% | -4.31% | -8.00 |
| Vol/OI >= 7x | 736 | -3.53% | -5.82% | -5.59 |
| Vol/OI >= 15x | 239 | -4.40% | -7.15% | -3.43 |

**Phase 3 — Best conditional filters**

Two filters materially strengthen the signal:
- **Call-heavy (C/P >= 1.25) + High IV (>2%)**: 40d alpha = -16.36% (t=-4.79, n=166)
- **High absolute volume (>10k contracts)**: 40d alpha = -11.26% (t=-6.22, n=293)
- Penny stocks (<$5): strongest raw alpha (-14.55% at 40d) but illiquid
- VIX < 15 (very calm markets): signal nearly disappears
- Thursday signals: dead (near-zero alpha)

**Phase 4 — Cross-signal overlay with insider data**

- Options spike + concurrent insider buying (±20d): alpha worsens to -11.83% at 20d vs -2.26% without — insider buying does not save the signal
- Insider buying with concurrent options spike: alpha deteriorates from +0.99% to near zero — confirms the options contamination filter deployed in the Form 4 scanner
- Call-heavy options + insider buying: -13.86% at 20d (n=17) — strongest combined short signal but small sample

**Regime analysis — 2025 signal decay**

Year-by-year consistency reveals significant regime dependence:

| Year | N | 40d Alpha | Significant? |
|------|---|-----------|---------------|
| 2021 | 262 | -6.95% | Yes (t=-4.33) |
| 2022 | 199 | -2.77% | No |
| 2023 | 195 | -8.60% | Yes (t=-3.88) |
| 2024 | 182 | -6.11% | Yes (t=-2.49) |
| 2025 | 339 | -0.62% | No (t=-0.44) |

The signal is effectively dead in 2025. Applying the call-heavy + high IV filter to 2025 events yields +0.69% alpha (wrong direction). Likely caused by structural changes in the options market — 0DTE volume growth has elevated Vol/OI ratios market-wide, reducing the informativeness of unusual activity flags.

**Conclusion**: The signal was real in 2021-2024 and shows strong aggregate statistics, but has not survived into 2025. Not deployed for live trading pending evidence of regime recovery.

## Data Source

DiscountOptionsData - daily end-of-day options snapshots with full Greeks, 2005-2026. Raw data not committed (577GB).

## Disclaimer

For research and educational purposes only. Not financial advice. Past backtested results do not guarantee future performance.

## License

MIT
