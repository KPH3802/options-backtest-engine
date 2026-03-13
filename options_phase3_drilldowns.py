#!/usr/bin/env python3
"""
Options Volume Backtest — Phase 3: L2 Drill-Downs
===================================================
Slices the contrarian signal by conditions to find where it's
strongest/weakest and whether any sub-population flips positive.

Reads backtest_returns.csv from Phase 2.
Pulls VIX data via yfinance (cached).

Usage:
  cd ~/Desktop/Claude_Programs/Trading_Programs/options_backtest
  python3 options_phase3_drilldowns.py

Output:
  options_phase3_results.txt  — upload to Claude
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

CSV_PATH = "backtest_returns.csv"
DB_PATH = "options_signals.db"
OUTPUT_TXT = "options_phase3_results.txt"

# Primary threshold for L2 analysis
PRIMARY_THRESH = 5.0

# Windows to report
WINDOWS = [5, 10, 20, 40, 60]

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
# STATS HELPER
# =============================================================================

def compute_stats(data, label, windows=WINDOWS):
    """Compute alpha stats for a subset. Returns formatted lines."""
    lines = []
    n = len(data)
    if n < 20:
        lines.append(f"  {label}: {n} events (too few)")
        return lines

    lines.append(f"\n  {label} ({n:,} events, {data['ticker'].nunique()} tickers)")
    lines.append(f"  {'Window':>8}  {'N':>6}  {'Alpha':>8}  {'Median':>8}  "
                 f"{'t-stat':>7}  {'p-val':>8}  {'Win%':>6}")
    lines.append(f"  {'-'*8}  {'-'*6}  {'-'*8}  {'-'*8}  "
                 f"{'-'*7}  {'-'*8}  {'-'*6}")

    for w in windows:
        col = f'alpha_{w}d'
        vals = data[col].dropna()
        nw = len(vals)
        if nw < 15:
            continue

        mean_a = vals.mean()
        median_a = vals.median()
        t, p = scipy_stats.ttest_1samp(vals, 0)
        win = (vals > 0).mean() * 100
        sig = "***" if p < 0.01 else ("**" if p < 0.05 else ("*" if p < 0.1 else ""))

        lines.append(
            f"  {w:>5}d  {nw:>6,}  {mean_a:>+7.2f}%  {median_a:>+7.2f}%  "
            f"{t:>+7.2f}  {p:>8.4f}{sig:3s}  {win:>5.1f}%"
        )

    return lines


# =============================================================================
# VIX DATA
# =============================================================================

def get_vix_data(date_min, date_max):
    """Fetch VIX daily closes via yfinance."""
    log("  Fetching VIX data...")
    start = (date_min - timedelta(days=10)).strftime('%Y-%m-%d')
    end = (date_max + timedelta(days=5)).strftime('%Y-%m-%d')

    try:
        vix = yf.download('^VIX', start=start, end=end, progress=False)
        if isinstance(vix.columns, pd.MultiIndex):
            vix.columns = vix.columns.get_level_values(0)
        vix = vix[['Close']].rename(columns={'Close': 'vix'})
        log(f"  VIX data: {len(vix):,} trading days")
        return vix
    except Exception as e:
        log(f"  VIX download failed: {e}")
        return None


def merge_vix(df, vix_df):
    """Merge VIX level onto signal events by date."""
    if vix_df is None:
        df['vix'] = np.nan
        return df

    df['signal_dt'] = pd.to_datetime(df['signal_date'])

    # For each signal date, find closest VIX reading
    vix_vals = []
    for dt in df['signal_dt']:
        mask = vix_df.index <= dt
        if mask.any():
            vix_vals.append(float(vix_df[mask].iloc[-1]['vix']))
        else:
            vix_vals.append(np.nan)

    df['vix'] = vix_vals
    return df


# =============================================================================
# EARNINGS PROXIMITY (approximate using IV level)
# =============================================================================
# We don't have an earnings calendar in the DB, but avg_iv serves as a proxy.
# Stocks near earnings typically have elevated IV. We'll bucket by IV percentile.


# =============================================================================
# DRILL-DOWN 1: VIX REGIME
# =============================================================================

def drilldown_vix(df):
    """Split by VIX level at time of signal."""
    section("L2 DRILL-DOWN 1: VIX REGIME")

    valid = df[df['vix'].notna()]
    log(f"  Events with VIX data: {len(valid):,}")

    # Quartile boundaries
    q25 = valid['vix'].quantile(0.25)
    q50 = valid['vix'].quantile(0.50)
    q75 = valid['vix'].quantile(0.75)
    log(f"  VIX quartiles: Q25={q25:.1f}, Q50={q50:.1f}, Q75={q75:.1f}")

    # Low VIX (calm markets)
    low = valid[valid['vix'] <= q25]
    for line in compute_stats(low, f"LOW VIX (≤{q25:.0f})"):
        log(line)

    # Medium-low
    medlow = valid[(valid['vix'] > q25) & (valid['vix'] <= q50)]
    for line in compute_stats(medlow, f"MEDIUM-LOW VIX ({q25:.0f}-{q50:.0f})"):
        log(line)

    # Medium-high
    medhigh = valid[(valid['vix'] > q50) & (valid['vix'] <= q75)]
    for line in compute_stats(medhigh, f"MEDIUM-HIGH VIX ({q50:.0f}-{q75:.0f})"):
        log(line)

    # High VIX (stressed markets)
    high = valid[valid['vix'] > q75]
    for line in compute_stats(high, f"HIGH VIX (>{q75:.0f})"):
        log(line)

    # Also test classic thresholds
    log(f"\n  Classic VIX thresholds:")

    calm = valid[valid['vix'] < 15]
    for line in compute_stats(calm, "VIX < 15 (very calm)"):
        log(line)

    normal = valid[(valid['vix'] >= 15) & (valid['vix'] < 20)]
    for line in compute_stats(normal, "VIX 15-20 (normal)"):
        log(line)

    elevated = valid[(valid['vix'] >= 20) & (valid['vix'] < 30)]
    for line in compute_stats(elevated, "VIX 20-30 (elevated)"):
        log(line)

    crisis = valid[valid['vix'] >= 30]
    for line in compute_stats(crisis, "VIX >= 30 (crisis)"):
        log(line)


# =============================================================================
# DRILL-DOWN 2: PRICE BUCKET (proxy for market cap)
# =============================================================================

def drilldown_price(df):
    """Split by stock price at time of signal."""
    section("L2 DRILL-DOWN 2: STOCK PRICE BUCKET")

    valid = df[df['underlying_price'].notna() & (df['underlying_price'] > 0)]
    log(f"  Events with price data: {len(valid):,}")

    buckets = [
        ("PENNY STOCKS (<$5)", valid[valid['underlying_price'] < 5]),
        ("SMALL ($5-$20)", valid[(valid['underlying_price'] >= 5) & (valid['underlying_price'] < 20)]),
        ("MID ($20-$50)", valid[(valid['underlying_price'] >= 20) & (valid['underlying_price'] < 50)]),
        ("LARGE ($50-$100)", valid[(valid['underlying_price'] >= 50) & (valid['underlying_price'] < 100)]),
        ("MEGA ($100+)", valid[valid['underlying_price'] >= 100]),
    ]

    for label, subset in buckets:
        for line in compute_stats(subset, label):
            log(line)


# =============================================================================
# DRILL-DOWN 3: CALL vs PUT SKEW (deeper cut)
# =============================================================================

def drilldown_skew(df):
    """Deeper call/put analysis with more granular buckets."""
    section("L2 DRILL-DOWN 3: CALL/PUT SKEW (GRANULAR)")

    valid = df[df['cp_ratio'].notna() & (df['cp_ratio'] > 0)]
    log(f"  Events with C/P ratio: {len(valid):,}")

    buckets = [
        ("EXTREME PUT (C/P < 0.25)", valid[valid['cp_ratio'] < 0.25]),
        ("STRONG PUT (0.25-0.5)", valid[(valid['cp_ratio'] >= 0.25) & (valid['cp_ratio'] < 0.5)]),
        ("MILD PUT (0.5-0.8)", valid[(valid['cp_ratio'] >= 0.5) & (valid['cp_ratio'] < 0.8)]),
        ("BALANCED (0.8-1.25)", valid[(valid['cp_ratio'] >= 0.8) & (valid['cp_ratio'] < 1.25)]),
        ("MILD CALL (1.25-2.0)", valid[(valid['cp_ratio'] >= 1.25) & (valid['cp_ratio'] < 2.0)]),
        ("STRONG CALL (2.0-5.0)", valid[(valid['cp_ratio'] >= 2.0) & (valid['cp_ratio'] < 5.0)]),
        ("EXTREME CALL (C/P > 5.0)", valid[valid['cp_ratio'] >= 5.0]),
    ]

    for label, subset in buckets:
        for line in compute_stats(subset, label):
            log(line)


# =============================================================================
# DRILL-DOWN 4: IMPLIED VOLATILITY LEVEL
# =============================================================================

def drilldown_iv(df):
    """Split by IV at time of signal (proxy for earnings/event proximity)."""
    section("L2 DRILL-DOWN 4: IMPLIED VOLATILITY LEVEL")

    valid = df[df['avg_iv'].notna() & (df['avg_iv'] > 0) & (df['avg_iv'] < 500)]
    log(f"  Events with valid IV: {len(valid):,}")

    q25 = valid['avg_iv'].quantile(0.25)
    q50 = valid['avg_iv'].quantile(0.50)
    q75 = valid['avg_iv'].quantile(0.75)
    log(f"  IV quartiles: Q25={q25:.1f}%, Q50={q50:.1f}%, Q75={q75:.1f}%")

    buckets = [
        (f"LOW IV (≤{q25:.0f}%)", valid[valid['avg_iv'] <= q25]),
        (f"MEDIUM-LOW IV ({q25:.0f}-{q50:.0f}%)", valid[(valid['avg_iv'] > q25) & (valid['avg_iv'] <= q50)]),
        (f"MEDIUM-HIGH IV ({q50:.0f}-{q75:.0f}%)", valid[(valid['avg_iv'] > q50) & (valid['avg_iv'] <= q75)]),
        (f"HIGH IV (>{q75:.0f}%)", valid[valid['avg_iv'] > q75]),
    ]

    for label, subset in buckets:
        for line in compute_stats(subset, label):
            log(line)

    # Extreme IV (likely near earnings/events)
    p90 = valid['avg_iv'].quantile(0.90)
    extreme_iv = valid[valid['avg_iv'] > p90]
    for line in compute_stats(extreme_iv, f"EXTREME IV (>{p90:.0f}%, top 10%)"):
        log(line)

    low_iv = valid[valid['avg_iv'] <= valid['avg_iv'].quantile(0.10)]
    for line in compute_stats(low_iv, f"VERY LOW IV (bottom 10%)"):
        log(line)


# =============================================================================
# DRILL-DOWN 5: VOLUME INTENSITY (absolute volume, not just ratio)
# =============================================================================

def drilldown_volume(df):
    """Split by absolute volume level — does dollar volume matter?"""
    section("L2 DRILL-DOWN 5: ABSOLUTE VOLUME LEVEL")

    valid = df[df['total_volume'].notna()]
    log(f"  Events: {len(valid):,}")

    q25 = valid['total_volume'].quantile(0.25)
    q50 = valid['total_volume'].quantile(0.50)
    q75 = valid['total_volume'].quantile(0.75)
    q90 = valid['total_volume'].quantile(0.90)
    log(f"  Volume quartiles: Q25={q25:,.0f}, Q50={q50:,.0f}, Q75={q75:,.0f}, P90={q90:,.0f}")

    buckets = [
        (f"LOW VOLUME (≤{q25:,.0f})", valid[valid['total_volume'] <= q25]),
        (f"MEDIUM VOLUME ({q25:,.0f}-{q75:,.0f})", valid[(valid['total_volume'] > q25) & (valid['total_volume'] <= q75)]),
        (f"HIGH VOLUME (>{q75:,.0f})", valid[valid['total_volume'] > q75]),
        (f"VERY HIGH VOLUME (>{q90:,.0f}, top 10%)", valid[valid['total_volume'] > q90]),
    ]

    for label, subset in buckets:
        for line in compute_stats(subset, label):
            log(line)


# =============================================================================
# DRILL-DOWN 6: DAY OF WEEK
# =============================================================================

def drilldown_day_of_week(df):
    """Split by day of week."""
    section("L2 DRILL-DOWN 6: DAY OF WEEK")

    df['dow'] = pd.to_datetime(df['signal_date']).dt.dayofweek
    days = {0: 'Monday', 1: 'Tuesday', 2: 'Wednesday', 3: 'Thursday', 4: 'Friday'}

    for dow_num, day_name in days.items():
        subset = df[df['dow'] == dow_num]
        for line in compute_stats(subset, day_name):
            log(line)


# =============================================================================
# DRILL-DOWN 7: SIGNAL INTENSITY (Vol/OI ratio tiers within >= 5x)
# =============================================================================

def drilldown_intensity(df):
    """Test if the contrarian effect scales with signal intensity."""
    section("L2 DRILL-DOWN 7: SIGNAL INTENSITY SCALING")
    log("  Does the contrarian effect get STRONGER at higher Vol/OI?")

    tiers = [
        ("5x-7x", df[(df['vol_oi_ratio'] >= 5) & (df['vol_oi_ratio'] < 7)]),
        ("7x-10x", df[(df['vol_oi_ratio'] >= 7) & (df['vol_oi_ratio'] < 10)]),
        ("10x-15x", df[(df['vol_oi_ratio'] >= 10) & (df['vol_oi_ratio'] < 15)]),
        ("15x-20x", df[(df['vol_oi_ratio'] >= 15) & (df['vol_oi_ratio'] < 20)]),
        ("20x+", df[df['vol_oi_ratio'] >= 20]),
    ]

    # Summary table for 20d alpha
    log(f"\n  20-day alpha by intensity tier:")
    log(f"  {'Tier':>10}  {'N':>6}  {'Alpha':>8}  {'p-val':>8}  {'Win%':>6}")
    log(f"  {'-'*10}  {'-'*6}  {'-'*8}  {'-'*8}  {'-'*6}")

    for label, subset in tiers:
        vals = subset['alpha_20d'].dropna()
        if len(vals) < 15:
            log(f"  {label:>10}  {len(vals):>6}  {'(few)':>8}")
            continue
        mean_a = vals.mean()
        t, p = scipy_stats.ttest_1samp(vals, 0)
        win = (vals > 0).mean() * 100
        sig = "***" if p < 0.01 else ("**" if p < 0.05 else ("*" if p < 0.1 else ""))
        log(f"  {label:>10}  {len(vals):>6,}  {mean_a:>+7.2f}%  {p:>8.4f}{sig:3s}  {win:>5.1f}%")

    # Full detail for each tier
    for label, subset in tiers:
        for line in compute_stats(subset, f"TIER {label}"):
            log(line)


# =============================================================================
# DRILL-DOWN 8: COMBINED FILTERS (best/worst combos)
# =============================================================================

def drilldown_combos(df):
    """Test promising filter combinations."""
    section("L2 DRILL-DOWN 8: COMBINED FILTER TESTS")

    log("  Testing whether combining conditions strengthens the signal:")

    # Combo 1: Call-heavy + High VIX (speculative froth in scared markets)
    if 'vix' in df.columns:
        combo1 = df[(df['cp_ratio'] >= 2.0) & (df['vix'].notna()) & (df['vix'] > 20)]
        for line in compute_stats(combo1, "CALL-HEAVY + VIX>20"):
            log(line)

    # Combo 2: Call-heavy + penny stock (maximum speculation)
    combo2 = df[(df['cp_ratio'] >= 2.0) &
                (df['underlying_price'].notna()) &
                (df['underlying_price'] < 5)]
    for line in compute_stats(combo2, "CALL-HEAVY + PENNY STOCK"):
        log(line)

    # Combo 3: Call-heavy + mid/large cap (institutional flow?)
    combo3 = df[(df['cp_ratio'] >= 2.0) &
                (df['underlying_price'].notna()) &
                (df['underlying_price'] >= 50)]
    for line in compute_stats(combo3, "CALL-HEAVY + $50+ STOCK"):
        log(line)

    # Combo 4: Put-heavy + large cap (smart money hedging?)
    combo4 = df[(df['cp_ratio'] <= 0.5) &
                (df['underlying_price'].notna()) &
                (df['underlying_price'] >= 50)]
    for line in compute_stats(combo4, "PUT-HEAVY + $50+ STOCK"):
        log(line)

    # Combo 5: Extreme volume spike + calm VIX (unusual activity in quiet market)
    if 'vix' in df.columns:
        combo5 = df[(df['vol_oi_ratio'] >= 10) &
                    (df['vix'].notna()) &
                    (df['vix'] < 18)]
        for line in compute_stats(combo5, "VOL/OI>=10 + CALM VIX (<18)"):
            log(line)

    # Combo 6: High IV + call-heavy (earnings speculation?)
    if 'avg_iv' in df.columns:
        iv_p75 = df['avg_iv'].quantile(0.75)
        combo6 = df[(df['avg_iv'] > iv_p75) & (df['cp_ratio'] >= 2.0)]
        for line in compute_stats(combo6, f"HIGH IV (>{iv_p75:.0f}%) + CALL-HEAVY"):
            log(line)

    # Combo 7: Low IV + extreme volume (real information? not just event-driven)
    if 'avg_iv' in df.columns:
        iv_p25 = df['avg_iv'].quantile(0.25)
        combo7 = df[(df['avg_iv'] <= iv_p25) & (df['vol_oi_ratio'] >= 10)]
        for line in compute_stats(combo7, f"LOW IV (≤{iv_p25:.0f}%) + VOL/OI>=10"):
            log(line)

    # Combo 8: Put-heavy + high IV (informed bearish bets near events)
    if 'avg_iv' in df.columns:
        combo8 = df[(df['cp_ratio'] <= 0.5) & (df['avg_iv'] > iv_p75)]
        for line in compute_stats(combo8, f"PUT-HEAVY + HIGH IV (>{iv_p75:.0f}%)"):
            log(line)


# =============================================================================
# VERDICT
# =============================================================================

def verdict(df):
    """Summarize findings and recommendations."""
    section("PHASE 3 VERDICT — L2 DRILL-DOWN SUMMARY")

    log("  KEY FINDINGS:")
    log("  (Review each drill-down above for details)")
    log("")
    log("  QUESTIONS TO ANSWER FROM THE DATA:")
    log("  1. Which VIX regime makes the contrarian signal strongest?")
    log("  2. Does the signal work on $50+ stocks or only junk?")
    log("  3. Is call-heavy always the worst, or do combos change this?")
    log("  4. Does high IV (near-earnings) amplify or weaken the effect?")
    log("  5. Does the contrarian effect scale linearly with Vol/OI ratio?")
    log("  6. Are there ANY sub-populations with POSITIVE alpha?")
    log("")
    log("  NEXT STEPS:")
    log("  - If strong sub-signals found: build targeted scanner filters")
    log("  - Phase 4: Cross-signal overlay with insider data")
    log("  - Load 2005-2020 data to test regime robustness")


# =============================================================================
# MAIN
# =============================================================================

def main():
    start_time = time.time()

    log("=" * 70)
    log("  OPTIONS VOLUME BACKTEST — Phase 3: L2 Drill-Downs")
    log(f"  Run date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    log("=" * 70)

    if not os.path.exists(CSV_PATH):
        log(f"\nERROR: {CSV_PATH} not found. Run Phase 2 first.")
        return

    # Load Phase 2 results
    log(f"\n  Loading {CSV_PATH}...")
    df = pd.read_csv(CSV_PATH)
    log(f"  Loaded {len(df):,} events")

    # Filter to primary threshold
    df_main = df[df['vol_oi_ratio'] >= PRIMARY_THRESH].copy()
    log(f"  Events at Vol/OI >= {PRIMARY_THRESH}: {len(df_main):,}")

    # Get VIX data
    date_min = pd.to_datetime(df_main['signal_date']).min()
    date_max = pd.to_datetime(df_main['signal_date']).max()
    vix_df = get_vix_data(date_min, date_max)
    df_main = merge_vix(df_main, vix_df)
    vix_valid = df_main['vix'].notna().sum()
    log(f"  Events with VIX: {vix_valid:,}")

    # Run all drill-downs
    drilldown_vix(df_main)
    drilldown_price(df_main)
    drilldown_skew(df_main)
    drilldown_iv(df_main)
    drilldown_volume(df_main)
    drilldown_day_of_week(df_main)
    drilldown_intensity(df_main)
    drilldown_combos(df_main)
    verdict(df_main)

    elapsed = time.time() - start_time
    log(f"\n  Total runtime: {elapsed:.1f} seconds")
    log(f"  Results file: {OUTPUT_TXT}")

    # Save
    with open(OUTPUT_TXT, 'w') as f:
        f.write('\n'.join(log_lines))
    log(f"  Output saved to {OUTPUT_TXT}")


if __name__ == "__main__":
    main()
