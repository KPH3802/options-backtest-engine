# options-backtest-engine

Processes 577GB of raw options data (DiscountOptionsData, 2005-2026) into a compact SQLite database and validates unusual options volume as an alpha signal.

## What It Does

- Extracts daily stock-level aggregates from raw option-level CSVs (~150K rows/day to ~2,500 symbols/day)
- Detects unusual options activity: Vol/OI ratio spikes, call/put imbalances, IV anomalies
- Backtests whether unusual options volume predicts forward equity returns
- Supports cross-signal analysis combining options flow with insider trading and short interest

## Features

- Year-folder-aware extraction: pass a full year directory, script walks all month subfolders automatically
- Skip-already-processed logic: safe to re-run, completed files are never double-counted
- Compresses 4-50GB/year of raw CSVs into ~100-200MB of aggregates per year
- Full Greeks captured: IV, Delta, Gamma, Vega, Theta, Rho per contract

## Architecture

    options_extract.py             - Raw CSV to SQLite extraction engine (year-by-year, iCloud-compatible)
    options_backtest_engine.py     - Signal validation: Vol/OI ratio vs. forward returns
    options_diagnostic.py          - Data quality checks and coverage analysis
    options_phase3_drilldowns.py   - L2 conditional analysis: sector, size, signal strength tiers
    options_phase4_cross_signal.py - Cross-signal: options flow x insider buys x short interest
    options_signals.db             - Output database (not committed, 1.2GB+)

## Database Schema

daily_aggregates table - one row per (date, symbol):
- call_volume, put_volume, total_volume
- call_oi, put_oi, total_oi
- vol_oi_ratio: primary signal (unusual activity detector)
- call_put_vol_ratio: directional sentiment
- avg_iv, max_iv: implied volatility metrics
- underlying_price, num_contracts, num_active

## Current DB Coverage

Years: 2005-2026 (partial) | Trading Days: 1,573 | Records: 7.4M | DB Size: 1.3 GB

2006-2020 processing in progress (iCloud download required year-by-year).

## Usage

    # Process one full year
    cd options_backtest/
    python3 options_extract.py ../discount_options_data/2006/

    # Prevent sleep during long runs
    caffeinate -i python3 options_extract.py ../discount_options_data/2006/

    # Check database status
    python3 options_extract.py --status

## Backtest Results

Signal validation in progress. Initial results from 2021-2026 data:
- Vol/OI >= 7x threshold identifies extreme unusual activity
- Cross-signal with insider buy clusters (Form 4) under active investigation
- Full backtest pending completion of 2005-2020 data extraction

## Data Source

DiscountOptionsData - daily end-of-day options snapshots with full Greeks, 2005-2026. Raw data not committed (577GB).

## Disclaimer

For research and educational purposes only. Not financial advice. Past backtested results do not guarantee future performance.

## License

MIT
