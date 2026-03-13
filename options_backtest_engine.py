#!/usr/bin/env python3
"""
Options Volume Backtest Engine (Phase 2)
=========================================
Measures forward stock returns after unusual options volume events.
Tests whether Vol/OI spikes predict stock movement.

Reads signal events from options_signals.db, pulls price data via
yfinance (cached locally), computes alpha vs SPY at multiple windows.

Usage:
  cd ~/Desktop/Claude_Programs/Trading_Programs/options_backtest
  python3 options_backtest_engine.py

Output:
  options_backtest_results.txt  — full statistical report (upload to Claude)
  backtest_returns.csv          — raw event-level data for further analysis

Runtime: ~20-30 min first run (price downloads), <60s after caching.
"""

import sqlite3
import os
import sys
import time
import warnings
from datetime import datetime, timedelta
from collections import defaultdict

import numpy as np
import pandas as pd
import yfinance as yf
from scipy import stats as scipy_stats

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# =============================================================================
# CONFIGURATION
# =============================================================================

DB_PATH = "options_signals.db"
OUTPUT_TXT = "options_backtest_results.txt"
OUTPUT_CSV = "backtest_returns.csv"

# Signal thresholds to test
THRESHOLDS = [3.0, 5.0, 7.0, 10.0, 15.0, 20.0]

# Minimum activity filters (same as diagnostic)
MIN_VOLUME = 500
MIN_OI = 100

# Forward return windows (trading days)
WINDOWS = [5, 10, 20, 40, 60]

# Price download buffer (calendar days beyond max window)
PRICE_BUFFER_DAYS = 100

# Rate limiting
SLEEP_BETWEEN_TICKERS = 0.15
PROGRESS_INTERVAL = 50

# =============================================================================
# LOGGING
# =============================================================================

log_lines = []


def log(msg=""):
    print(msg)
    log_lines.append(msg)


def section(title):
    log(f"\n{'=' * 70}")
    log(f"  {title}")
    log(f"{'=' * 70}")


# =============================================================================
# STEP 1: Extract signal events from database
# =============================================================================

def extract_signals(conn):
    """Pull all events that meet minimum activity thresholds."""
    section("STEP 1: EXTRACTING SIGNAL EVENTS")

    # Get all records with meaningful activity
    query = """
        SELECT symbol, data_date, total_volume, total_oi, vol_oi_ratio,
               call_volume, put_volume, avg_iv, max_iv,
               underlying_price, call_put_vol_ratio, num_contracts
        FROM daily_aggregates
        WHERE total_volume >= ?
          AND total_oi >= ?
          AND vol_oi_ratio >= ?
        ORDER BY data_date, symbol
    """
    # Pull everything at lowest threshold — we filter in analysis
    min_thresh = min(THRESHOLDS)
    df = pd.read_sql_query(query, conn, params=(MIN_VOLUME, MIN_OI, min_thresh))
    df['data_date'] = pd.to_datetime(df['data_date'])

    log(f"  Events at Vol/OI >= {min_thresh}: {len(df):,}")
    log(f"  Unique tickers: {df['symbol'].nunique():,}")
    log(f"  Date range: {df['data_date'].min().date()} to {df['data_date'].max().date()}")

    # Show threshold breakdown
    log(f"\n  Threshold breakdown:")
    for t in THRESHOLDS:
        n = len(df[df['vol_oi_ratio'] >= t])
        log(f"    Vol/OI >= {t:>5.1f}: {n:>6,} events")

    # Use the pre-computed call/put ratio from DB (already capped at reasonable values)
    df['cp_ratio'] = df['call_put_vol_ratio'].clip(0, 50)

    return df


# =============================================================================
# STEP 2: Price cache management
# =============================================================================

def setup_price_cache(conn):
    """Create price cache table if it doesn't exist."""
    conn.execute("""
        CREATE TABLE IF NOT EXISTS price_cache (
            ticker TEXT,
            date TEXT,
            close REAL,
            PRIMARY KEY (ticker, date)
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_pc_ticker ON price_cache(ticker)")
    conn.commit()


def get_cached_prices(conn, ticker):
    """Get all cached prices for a ticker as a DataFrame."""
    rows = conn.execute(
        "SELECT date, close FROM price_cache WHERE ticker=? ORDER BY date",
        (ticker,)
    ).fetchall()
    if not rows:
        return pd.DataFrame(columns=['close'])
    df = pd.DataFrame(rows, columns=['date', 'close'])
    df['date'] = pd.to_datetime(df['date'])
    df = df.set_index('date').sort_index()
    return df


def cache_prices(conn, ticker, price_df):
    """Store price data in cache."""
    for dt, row in price_df.iterrows():
        try:
            conn.execute(
                "INSERT OR REPLACE INTO price_cache (ticker, date, close) VALUES (?,?,?)",
                (ticker, dt.strftime('%Y-%m-%d'), float(row['close']))
            )
        except Exception:
            pass
    conn.commit()


def fetch_prices(conn, tickers, date_min, date_max):
    """
    Fetch price data for all tickers. Uses cache first, then yfinance.
    Returns dict of {ticker: DataFrame with date index and close column}.
    """
    section("STEP 2: FETCHING PRICE DATA")

    setup_price_cache(conn)

    # Always need SPY
    all_tickers = sorted(set(list(tickers) + ['SPY']))
    log(f"  Tickers needed: {len(all_tickers):,}")

    # Check what's already cached
    cached_counts = {}
    cur = conn.execute(
        "SELECT ticker, COUNT(*) FROM price_cache GROUP BY ticker"
    )
    for row in cur:
        cached_counts[row[0]] = row[1]

    # Determine which tickers need downloading
    # Need prices from date_min - buffer to date_max + buffer
    start = (date_min - timedelta(days=10)).strftime('%Y-%m-%d')
    end = (date_max + timedelta(days=PRICE_BUFFER_DAYS)).strftime('%Y-%m-%d')

    to_download = []
    already_cached = 0
    for ticker in all_tickers:
        if cached_counts.get(ticker, 0) > 100:
            # Probably have enough — verify date range later
            already_cached += 1
        else:
            to_download.append(ticker)

    log(f"  Already cached: {already_cached:,}")
    log(f"  Need to download: {len(to_download):,}")

    # Download missing tickers
    if to_download:
        log(f"\n  Downloading from yfinance ({start} to {end})...")
        fetched = 0
        errors = 0

        for i, ticker in enumerate(to_download):
            try:
                data = yf.download(
                    ticker, start=start, end=end,
                    progress=False, auto_adjust=True
                )
                if data is not None and len(data) > 0:
                    if isinstance(data.columns, pd.MultiIndex):
                        data.columns = data.columns.get_level_values(0)
                    close_df = data[['Close']].rename(columns={'Close': 'close'})
                    cache_prices(conn, ticker, close_df)
                    fetched += 1
                else:
                    errors += 1
            except Exception:
                errors += 1

            if (i + 1) % PROGRESS_INTERVAL == 0:
                log(f"    {i+1}/{len(to_download)} "
                    f"({fetched} OK, {errors} errors)")
            time.sleep(SLEEP_BETWEEN_TICKERS)

        log(f"  Download complete: {fetched} fetched, {errors} errors")

    # Load all prices from cache
    log(f"\n  Loading all prices from cache...")
    price_data = {}
    for ticker in all_tickers:
        df = get_cached_prices(conn, ticker)
        if len(df) > 0:
            price_data[ticker] = df

    log(f"  Tickers with price data: {len(price_data):,}")

    return price_data


# =============================================================================
# STEP 3: Compute forward returns
# =============================================================================

def compute_returns(signals_df, price_data):
    """
    For each signal event, compute forward returns at each window.
    Uses trading days (index positions), not calendar days.
    """
    section("STEP 3: COMPUTING FORWARD RETURNS")

    spy_prices = price_data.get('SPY')
    if spy_prices is None:
        log("  ERROR: No SPY price data. Cannot compute alpha.")
        return pd.DataFrame()

    results = []
    missing_ticker = 0
    missing_dates = 0
    computed = 0

    total = len(signals_df)
    log(f"  Processing {total:,} signal events...")

    for idx, row in signals_df.iterrows():
        ticker = row['symbol']
        signal_date = row['data_date']

        # Skip if no price data for this ticker
        if ticker not in price_data:
            missing_ticker += 1
            continue

        tk_prices = price_data[ticker]

        # Find entry: first trading day on or after signal date
        entry_mask = tk_prices.index >= signal_date
        if not entry_mask.any():
            missing_dates += 1
            continue

        entry_idx = tk_prices.index[entry_mask][0]
        entry_price = float(tk_prices.loc[entry_idx, 'close'])

        # SPY entry on same date
        spy_entry_mask = spy_prices.index >= entry_idx
        if not spy_entry_mask.any():
            missing_dates += 1
            continue
        spy_entry_idx = spy_prices.index[spy_entry_mask][0]
        spy_entry_price = float(spy_prices.loc[spy_entry_idx, 'close'])

        # Build result row
        result = {
            'ticker': ticker,
            'signal_date': signal_date.strftime('%Y-%m-%d'),
            'entry_date': entry_idx.strftime('%Y-%m-%d'),
            'entry_price': entry_price,
            'vol_oi_ratio': row['vol_oi_ratio'],
            'total_volume': row['total_volume'],
            'total_oi': row['total_oi'],
            'call_volume': row['call_volume'],
            'put_volume': row['put_volume'],
            'cp_ratio': row['cp_ratio'],
            'avg_iv': row['avg_iv'],
            'underlying_price': row['underlying_price'],
        }

        # Get trading day positions after entry
        tk_future = tk_prices[tk_prices.index >= entry_idx]
        spy_future = spy_prices[spy_prices.index >= entry_idx]

        for w in WINDOWS:
            if len(tk_future) > w and len(spy_future) > w:
                exit_price = float(tk_future.iloc[w]['close'])
                exit_date = tk_future.index[w]

                # Find SPY on same calendar date
                spy_on_exit = spy_prices[spy_prices.index >= exit_date]
                if len(spy_on_exit) > 0:
                    spy_exit_price = float(spy_on_exit.iloc[0]['close'])
                    stock_ret = (exit_price / entry_price - 1) * 100
                    spy_ret = (spy_exit_price / spy_entry_price - 1) * 100
                    alpha = stock_ret - spy_ret

                    result[f'ret_{w}d'] = round(stock_ret, 4)
                    result[f'spy_{w}d'] = round(spy_ret, 4)
                    result[f'alpha_{w}d'] = round(alpha, 4)
                else:
                    result[f'ret_{w}d'] = None
                    result[f'spy_{w}d'] = None
                    result[f'alpha_{w}d'] = None
            else:
                result[f'ret_{w}d'] = None
                result[f'spy_{w}d'] = None
                result[f'alpha_{w}d'] = None

        results.append(result)
        computed += 1

        if (computed) % 500 == 0:
            log(f"    Computed {computed:,} / {total:,}...")

    results_df = pd.DataFrame(results)
    log(f"\n  Results:")
    log(f"    Computed: {computed:,}")
    log(f"    Missing ticker (no price data): {missing_ticker:,}")
    log(f"    Missing dates (no entry/exit): {missing_dates:,}")

    return results_df


# =============================================================================
# STEP 4: Statistical analysis
# =============================================================================

def analyze_threshold(results_df, threshold, label=""):
    """Run full statistical analysis for a given threshold tier."""
    subset = results_df[results_df['vol_oi_ratio'] >= threshold].copy()
    n = len(subset)

    if n < 20:
        return None

    stats = {
        'threshold': threshold,
        'label': label,
        'n_events': n,
        'n_tickers': subset['ticker'].nunique(),
        'windows': {}
    }

    for w in WINDOWS:
        col = f'alpha_{w}d'
        data = subset[col].dropna()
        n_w = len(data)

        if n_w < 20:
            continue

        mean_alpha = data.mean()
        median_alpha = data.median()
        std_alpha = data.std()
        se = std_alpha / np.sqrt(n_w)

        # t-test: is alpha different from 0?
        t_stat, p_val = scipy_stats.ttest_1samp(data, 0)

        # 95% CI
        ci_low = mean_alpha - 1.96 * se
        ci_high = mean_alpha + 1.96 * se

        # Win rate (alpha > 0)
        win_rate = (data > 0).mean() * 100

        # Raw return stats
        ret_col = f'ret_{w}d'
        spy_col = f'spy_{w}d'
        ret_data = subset[ret_col].dropna()
        spy_data = subset[spy_col].dropna()

        stats['windows'][w] = {
            'n': n_w,
            'mean_alpha': mean_alpha,
            'median_alpha': median_alpha,
            'std': std_alpha,
            'se': se,
            't_stat': t_stat,
            'p_val': p_val,
            'ci_low': ci_low,
            'ci_high': ci_high,
            'win_rate': win_rate,
            'mean_ret': ret_data.mean() if len(ret_data) > 0 else None,
            'mean_spy': spy_data.mean() if len(spy_data) > 0 else None,
        }

    return stats


def format_stats(stats):
    """Format statistical results for output."""
    lines = []
    if stats is None:
        lines.append("  Insufficient data (< 20 events)")
        return lines

    label = stats.get('label', '')
    lines.append(f"  {label}")
    lines.append(f"  Events: {stats['n_events']:,}  |  Tickers: {stats['n_tickers']:,}")
    lines.append("")
    lines.append(f"  {'Window':>8}  {'N':>6}  {'Alpha':>8}  {'Median':>8}  "
                 f"{'StdDev':>8}  {'t-stat':>7}  {'p-val':>8}  "
                 f"{'95% CI':>16}  {'Win%':>6}  {'Ret':>7}  {'SPY':>7}")
    lines.append(f"  {'-'*8}  {'-'*6}  {'-'*8}  {'-'*8}  "
                 f"{'-'*8}  {'-'*7}  {'-'*8}  "
                 f"{'-'*16}  {'-'*6}  {'-'*7}  {'-'*7}")

    for w in WINDOWS:
        if w not in stats['windows']:
            continue
        s = stats['windows'][w]
        sig = ""
        if s['p_val'] < 0.01:
            sig = "***"
        elif s['p_val'] < 0.05:
            sig = "**"
        elif s['p_val'] < 0.10:
            sig = "*"

        ci_str = f"[{s['ci_low']:+.2f}, {s['ci_high']:+.2f}]"
        ret_str = f"{s['mean_ret']:+.2f}%" if s['mean_ret'] is not None else "N/A"
        spy_str = f"{s['mean_spy']:+.2f}%" if s['mean_spy'] is not None else "N/A"

        lines.append(
            f"  {w:>5}d  {s['n']:>6,}  {s['mean_alpha']:>+7.2f}%  "
            f"{s['median_alpha']:>+7.2f}%  {s['std']:>7.2f}%  "
            f"{s['t_stat']:>+7.2f}  {s['p_val']:>8.4f}{sig:3s}  "
            f"{ci_str:>16}  {s['win_rate']:>5.1f}%  {ret_str:>7}  {spy_str:>7}"
        )

    return lines


# =============================================================================
# STEP 5: Concentration check
# =============================================================================

def concentration_check(results_df, threshold):
    """Check if results are dominated by a few tickers."""
    subset = results_df[results_df['vol_oi_ratio'] >= threshold]
    ticker_counts = subset['ticker'].value_counts()

    lines = []
    lines.append(f"\n  Ticker concentration (Vol/OI >= {threshold}):")
    lines.append(f"  Top 10 tickers by event count:")

    top10 = ticker_counts.head(10)
    total = len(subset)
    top10_pct = top10.sum() / total * 100

    for ticker, count in top10.items():
        pct = count / total * 100
        lines.append(f"    {ticker:<8} {count:>5} events ({pct:.1f}%)")

    lines.append(f"  Top 10 = {top10_pct:.1f}% of all events")

    if top10_pct > 30:
        lines.append(f"  ⚠️  WARNING: Top 10 tickers dominate >30% of events")
    else:
        lines.append(f"  ✅  Diversified — no single-ticker dependency")

    return lines


# =============================================================================
# STEP 6: Call vs Put analysis
# =============================================================================

def call_put_analysis(results_df, threshold):
    """Split results by call-heavy vs put-heavy vs balanced."""
    subset = results_df[results_df['vol_oi_ratio'] >= threshold].copy()
    subset = subset[subset['cp_ratio'].notna()]

    # Define buckets
    call_heavy = subset[subset['cp_ratio'] >= 2.0]  # 2:1+ calls
    put_heavy = subset[subset['cp_ratio'] <= 0.5]    # 2:1+ puts
    balanced = subset[(subset['cp_ratio'] > 0.5) & (subset['cp_ratio'] < 2.0)]

    lines = []
    lines.append(f"\n  Call/Put Split (Vol/OI >= {threshold}):")
    lines.append(f"  Call-heavy (C/P >= 2.0): {len(call_heavy):,} events")
    lines.append(f"  Put-heavy  (C/P <= 0.5): {len(put_heavy):,} events")
    lines.append(f"  Balanced:                {len(balanced):,} events")

    for label, group in [("CALL-HEAVY", call_heavy),
                          ("PUT-HEAVY", put_heavy),
                          ("BALANCED", balanced)]:
        if len(group) < 20:
            lines.append(f"\n  {label}: Too few events for stats")
            continue

        lines.append(f"\n  {label} ({len(group):,} events):")
        lines.append(f"  {'Window':>8}  {'N':>6}  {'Alpha':>8}  {'p-val':>8}  {'Win%':>6}")
        lines.append(f"  {'-'*8}  {'-'*6}  {'-'*8}  {'-'*8}  {'-'*6}")

        for w in WINDOWS:
            col = f'alpha_{w}d'
            data = group[col].dropna()
            if len(data) < 20:
                continue
            mean_a = data.mean()
            t, p = scipy_stats.ttest_1samp(data, 0)
            win = (data > 0).mean() * 100
            sig = "***" if p < 0.01 else ("**" if p < 0.05 else ("*" if p < 0.1 else ""))
            lines.append(
                f"  {w:>5}d  {len(data):>6,}  {mean_a:>+7.2f}%  "
                f"{p:>8.4f}{sig:3s}  {win:>5.1f}%"
            )

    return lines


# =============================================================================
# STEP 7: Year-by-year consistency
# =============================================================================

def yearly_analysis(results_df, threshold):
    """Check if the signal is consistent across years."""
    subset = results_df[results_df['vol_oi_ratio'] >= threshold].copy()
    subset['year'] = pd.to_datetime(subset['signal_date']).dt.year

    lines = []
    lines.append(f"\n  Year-by-Year Consistency (Vol/OI >= {threshold}):")

    for w in [10, 20, 60]:
        col = f'alpha_{w}d'
        lines.append(f"\n  {w}-day alpha by year:")
        lines.append(f"  {'Year':>6}  {'N':>6}  {'Alpha':>8}  {'Win%':>6}  {'Significant?':>12}")
        lines.append(f"  {'-'*6}  {'-'*6}  {'-'*8}  {'-'*6}  {'-'*12}")

        for year in sorted(subset['year'].unique()):
            yr_data = subset[subset['year'] == year][col].dropna()
            if len(yr_data) < 10:
                lines.append(f"  {year:>6}  {len(yr_data):>6}  {'(too few)':>8}")
                continue

            mean_a = yr_data.mean()
            win = (yr_data > 0).mean() * 100
            t, p = scipy_stats.ttest_1samp(yr_data, 0)
            sig_str = "Yes (p<.05)" if p < 0.05 else ("Marginal" if p < 0.1 else "No")
            lines.append(
                f"  {year:>6}  {len(yr_data):>6,}  {mean_a:>+7.2f}%  "
                f"{win:>5.1f}%  {sig_str:>12}"
            )

    return lines


# =============================================================================
# MAIN
# =============================================================================

def main():
    start_time = time.time()

    log("=" * 70)
    log("  OPTIONS VOLUME BACKTEST ENGINE — Phase 2")
    log(f"  Run date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    log("=" * 70)

    if not os.path.exists(DB_PATH):
        log(f"\nERROR: {DB_PATH} not found.")
        log("Run this from ~/Desktop/Claude_Programs/Trading_Programs/options_backtest/")
        return

    conn = sqlite3.connect(DB_PATH)

    # Step 1: Extract signals
    signals_df = extract_signals(conn)

    # Step 2: Fetch prices
    date_min = signals_df['data_date'].min()
    date_max = signals_df['data_date'].max()
    tickers = signals_df['symbol'].unique().tolist()
    price_data = fetch_prices(conn, tickers, date_min, date_max)

    # Step 3: Compute forward returns
    results_df = compute_returns(signals_df, price_data)

    if len(results_df) == 0:
        log("\nERROR: No results computed. Check price data.")
        conn.close()
        return

    # Save raw results
    results_df.to_csv(OUTPUT_CSV, index=False)
    log(f"\n  Raw results saved: {OUTPUT_CSV} ({len(results_df):,} rows)")

    # Step 4: Statistical analysis by threshold tier
    section("STEP 4: RESULTS BY THRESHOLD TIER")

    for thresh in THRESHOLDS:
        log(f"\n{'-' * 70}")
        stats = analyze_threshold(
            results_df, thresh,
            label=f"VOL/OI >= {thresh:.0f}x"
        )
        for line in format_stats(stats):
            log(line)

    # Step 5: Concentration check at key thresholds
    section("STEP 5: TICKER CONCENTRATION")
    for thresh in [5.0, 10.0]:
        for line in concentration_check(results_df, thresh):
            log(line)

    # Step 6: Call vs Put split
    section("STEP 6: CALL vs PUT ANALYSIS")
    for thresh in [5.0]:
        for line in call_put_analysis(results_df, thresh):
            log(line)

    # Step 7: Year-by-year
    section("STEP 7: YEAR-BY-YEAR CONSISTENCY")
    for line in yearly_analysis(results_df, 5.0):
        log(line)

    # Summary verdict
    section("VERDICT")

    # Check the Vol/OI >= 5 results at 20d as the primary signal
    primary = analyze_threshold(results_df, 5.0)
    if primary and 20 in primary['windows']:
        s = primary['windows'][20]
        alpha = s['mean_alpha']
        p = s['p_val']
        win = s['win_rate']

        if p < 0.05 and alpha > 0:
            log(f"  ✅ SIGNAL DETECTED: +{alpha:.2f}% alpha at 20d (p={p:.4f}, win={win:.1f}%)")
            log(f"     Proceed to Phase 3 (L2 drill-downs)")
        elif p < 0.10 and alpha > 0:
            log(f"  ⚠️  MARGINAL SIGNAL: +{alpha:.2f}% alpha at 20d (p={p:.4f}, win={win:.1f}%)")
            log(f"     L2 drill-downs may reveal sub-signals worth trading")
        elif alpha > 0:
            log(f"  ❌ NO SIGNIFICANT ALPHA: +{alpha:.2f}% at 20d (p={p:.4f})")
            log(f"     Consider: higher thresholds, call/put split, or cross-signal overlay")
        else:
            log(f"  ❌ NEGATIVE ALPHA: {alpha:.2f}% at 20d")
            log(f"     Signal may be contrarian or crowded")
    else:
        log(f"  ❌ Insufficient data at Vol/OI >= 5 for 20-day window")

    elapsed = time.time() - start_time
    log(f"\n  Total runtime: {elapsed/60:.1f} minutes")
    log(f"  Results file: {OUTPUT_TXT}")
    log(f"  Raw data: {OUTPUT_CSV}")

    # Save full output
    with open(OUTPUT_TXT, 'w') as f:
        f.write('\n'.join(log_lines))
    log(f"\n  Output saved to {OUTPUT_TXT}")

    conn.close()


if __name__ == "__main__":
    main()
