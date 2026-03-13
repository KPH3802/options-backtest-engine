#!/usr/bin/env python3
"""
Options Volume Backtest — Phase 4: Cross-Signal Overlay
=========================================================
Joins options volume spikes with insider buying clusters to answer:

1. When insiders buy AND options volume spikes, what happens?
   → Does insider conviction override retail crowding?
2. When options volume spikes WITHOUT insider buying, what happens?
   → Pure retail speculation baseline
3. When insiders buy WITHOUT options volume spike, what happens?
   → Clean insider signal baseline

Usage:
  cd ~/Desktop/Claude_Programs/Trading_Programs/options_backtest
  python3 options_phase4_cross_signal.py

Requires:
  - backtest_returns.csv (from Phase 2)
  - ../form4_scanner/insider_backtest_results.db

Output:
  options_phase4_results.txt  — upload to Claude
"""

import sqlite3
import os
import sys
import time
import warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# =============================================================================
# CONFIGURATION
# =============================================================================

OPTIONS_CSV = "backtest_returns.csv"
INSIDER_DB = "../form4_scanner/insider_backtest_results.db"
OUTPUT_TXT = "options_phase4_results.txt"

# Primary options threshold
OPTIONS_THRESH = 5.0

# Time windows to check for coincidence (trading days before/after)
# If insider cluster occurs within ±WINDOW days of options spike, they're "coincident"
COINCIDENCE_WINDOWS = [5, 10, 20, 30]

# Forward return windows
RETURN_WINDOWS = [5, 10, 20, 40, 60]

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
# STATS HELPERS
# =============================================================================

def compute_stats(data, alpha_prefix, label, windows=RETURN_WINDOWS):
    """Compute alpha stats for a subset."""
    lines = []
    n = len(data)
    if n < 15:
        lines.append(f"  {label}: {n} events (too few for stats)")
        return lines

    ticker_count = data['ticker'].nunique() if 'ticker' in data.columns else '?'
    lines.append(f"\n  {label} ({n:,} events, {ticker_count} tickers)")
    lines.append(f"  {'Window':>8}  {'N':>6}  {'Alpha':>8}  {'Median':>8}  "
                 f"{'t-stat':>7}  {'p-val':>8}  {'Win%':>6}")
    lines.append(f"  {'-'*8}  {'-'*6}  {'-'*8}  {'-'*8}  "
                 f"{'-'*7}  {'-'*8}  {'-'*6}")

    for w in windows:
        col = f'{alpha_prefix}{w}d'
        if col not in data.columns:
            continue
        vals = data[col].dropna()
        nw = len(vals)
        if nw < 10:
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


def compare_groups(group_a, group_b, col, label_a, label_b):
    """Two-sample t-test comparing alpha between groups."""
    vals_a = group_a[col].dropna()
    vals_b = group_b[col].dropna()

    if len(vals_a) < 10 or len(vals_b) < 10:
        return None

    t, p = scipy_stats.ttest_ind(vals_a, vals_b)
    return {
        'label_a': label_a,
        'label_b': label_b,
        'n_a': len(vals_a),
        'n_b': len(vals_b),
        'mean_a': vals_a.mean(),
        'mean_b': vals_b.mean(),
        'diff': vals_a.mean() - vals_b.mean(),
        't': t,
        'p': p
    }


# =============================================================================
# DATA LOADING
# =============================================================================

def load_options_data():
    """Load options volume events from Phase 2."""
    log(f"  Loading options data from {OPTIONS_CSV}...")
    df = pd.read_csv(OPTIONS_CSV)
    df = df[df['vol_oi_ratio'] >= OPTIONS_THRESH].copy()
    df['signal_dt'] = pd.to_datetime(df['signal_date'])
    log(f"  Options events (Vol/OI >= {OPTIONS_THRESH}): {len(df):,}")
    log(f"  Tickers: {df['ticker'].nunique():,}")
    log(f"  Date range: {df['signal_date'].min()} to {df['signal_date'].max()}")
    return df


def load_insider_data():
    """Load insider cluster events with forward returns."""
    log(f"\n  Loading insider data from {INSIDER_DB}...")

    if not os.path.exists(INSIDER_DB):
        log(f"  ERROR: {INSIDER_DB} not found!")
        return None

    conn = sqlite3.connect(INSIDER_DB)
    df = pd.read_sql_query("""
        SELECT ticker, company, signal_date, entry_date,
               num_insiders, num_transactions, total_dollars,
               avg_price, roles, has_csuite, has_ceo, has_cfo,
               alpha_5d, alpha_10d, alpha_20d, alpha_40d, alpha_60d,
               ret_5d, ret_10d, ret_20d, ret_40d, ret_60d,
               year
        FROM backtest_results
        WHERE signal_date >= '2021-01-01'
    """, conn)
    conn.close()

    df['signal_dt'] = pd.to_datetime(df['signal_date'])
    log(f"  Insider cluster events (2021+): {len(df):,}")
    log(f"  Tickers: {df['ticker'].nunique():,}")
    log(f"  Date range: {df['signal_date'].min()} to {df['signal_date'].max()}")
    return df


# =============================================================================
# CROSS-SIGNAL MATCHING
# =============================================================================

def find_coincidences(options_df, insider_df, window_days):
    """
    For each options event, check if there's an insider cluster
    within ±window_days on the same ticker. And vice versa.

    Returns:
        opt_with_insider: options events that have concurrent insider buying
        opt_without_insider: options events with no concurrent insider buying
        ins_with_options: insider events that have concurrent options volume
        ins_without_options: insider events with no concurrent options volume
    """
    window_td = timedelta(days=window_days * 1.5)  # calendar days ≈ trading days * 1.5

    # Build insider lookup: ticker -> list of signal dates
    insider_by_ticker = {}
    for _, row in insider_df.iterrows():
        tk = row['ticker']
        if tk not in insider_by_ticker:
            insider_by_ticker[tk] = []
        insider_by_ticker[tk].append(row['signal_dt'])

    # Build options lookup: ticker -> list of signal dates
    options_by_ticker = {}
    for _, row in options_df.iterrows():
        tk = row['ticker']
        if tk not in options_by_ticker:
            options_by_ticker[tk] = []
        options_by_ticker[tk].append(row['signal_dt'])

    # Tag options events
    opt_has_insider = []
    for idx, row in options_df.iterrows():
        tk = row['ticker']
        dt = row['signal_dt']
        has_match = False
        if tk in insider_by_ticker:
            for ins_dt in insider_by_ticker[tk]:
                if abs((dt - ins_dt).days) <= window_days * 1.5:
                    has_match = True
                    break
        opt_has_insider.append(has_match)

    options_df = options_df.copy()
    options_df['has_insider'] = opt_has_insider

    # Tag insider events
    ins_has_options = []
    for idx, row in insider_df.iterrows():
        tk = row['ticker']
        dt = row['signal_dt']
        has_match = False
        if tk in options_by_ticker:
            for opt_dt in options_by_ticker[tk]:
                if abs((dt - opt_dt).days) <= window_days * 1.5:
                    has_match = True
                    break
        ins_has_options.append(has_match)

    insider_df = insider_df.copy()
    insider_df['has_options'] = ins_has_options

    opt_with = options_df[options_df['has_insider'] == True]
    opt_without = options_df[options_df['has_insider'] == False]
    ins_with = insider_df[insider_df['has_options'] == True]
    ins_without = insider_df[insider_df['has_options'] == False]

    return opt_with, opt_without, ins_with, ins_without


# =============================================================================
# ANALYSIS
# =============================================================================

def analyze_cross_signal(options_df, insider_df):
    """Main cross-signal analysis across multiple coincidence windows."""

    section("CROSS-SIGNAL OVERVIEW")
    log(f"  Options events: {len(options_df):,} (Vol/OI >= {OPTIONS_THRESH})")
    log(f"  Insider clusters: {len(insider_df):,} (2021+)")

    # Ticker overlap
    opt_tickers = set(options_df['ticker'].unique())
    ins_tickers = set(insider_df['ticker'].unique())
    overlap = opt_tickers & ins_tickers
    log(f"  Options tickers: {len(opt_tickers):,}")
    log(f"  Insider tickers: {len(ins_tickers):,}")
    log(f"  Ticker overlap: {len(overlap):,}")

    # =================================================================
    # TEST EACH COINCIDENCE WINDOW
    # =================================================================
    for window in COINCIDENCE_WINDOWS:
        section(f"COINCIDENCE WINDOW: ±{window} TRADING DAYS")

        opt_w, opt_wo, ins_w, ins_wo = find_coincidences(
            options_df, insider_df, window
        )

        log(f"\n  Matching results:")
        log(f"    Options WITH insider buying:    {len(opt_w):>5,} ({100*len(opt_w)/len(options_df):.1f}%)")
        log(f"    Options WITHOUT insider buying: {len(opt_wo):>5,} ({100*len(opt_wo)/len(options_df):.1f}%)")
        log(f"    Insiders WITH options spike:    {len(ins_w):>5,} ({100*len(ins_w)/len(insider_df):.1f}%)")
        log(f"    Insiders WITHOUT options spike: {len(ins_wo):>5,} ({100*len(ins_wo)/len(insider_df):.1f}%)")

        # --- OPTIONS perspective ---
        log(f"\n  --- OPTIONS EVENT PERSPECTIVE ---")
        log(f"  Question: Does concurrent insider buying save the options signal?")

        for line in compute_stats(opt_w, 'alpha_', f"OPTIONS + INSIDER BUYING (±{window}d)"):
            log(line)

        for line in compute_stats(opt_wo, 'alpha_', f"OPTIONS ALONE (no insider)"):
            log(line)

        # Head-to-head comparison
        log(f"\n  Head-to-head (options+insider vs options alone):")
        log(f"  {'Window':>8}  {'w/ Insider':>10}  {'w/o Insider':>12}  {'Diff':>8}  {'p-val':>8}")
        log(f"  {'-'*8}  {'-'*10}  {'-'*12}  {'-'*8}  {'-'*8}")

        for w in RETURN_WINDOWS:
            result = compare_groups(opt_w, opt_wo, f'alpha_{w}d',
                                    'w/ insider', 'w/o insider')
            if result:
                sig = "***" if result['p'] < 0.01 else ("**" if result['p'] < 0.05 else ("*" if result['p'] < 0.1 else ""))
                log(f"  {w:>5}d  {result['mean_a']:>+9.2f}%  {result['mean_b']:>+11.2f}%  "
                    f"{result['diff']:>+7.2f}%  {result['p']:>8.4f}{sig}")

        # --- INSIDER perspective ---
        log(f"\n  --- INSIDER EVENT PERSPECTIVE ---")
        log(f"  Question: Does concurrent options volume kill the insider signal?")

        for line in compute_stats(ins_w, 'alpha_', f"INSIDER + OPTIONS SPIKE (±{window}d)"):
            log(line)

        for line in compute_stats(ins_wo, 'alpha_', f"INSIDER ALONE (no options spike)"):
            log(line)

        # Head-to-head comparison
        log(f"\n  Head-to-head (insider+options vs insider alone):")
        log(f"  {'Window':>8}  {'w/ Options':>10}  {'w/o Options':>12}  {'Diff':>8}  {'p-val':>8}")
        log(f"  {'-'*8}  {'-'*10}  {'-'*12}  {'-'*8}  {'-'*8}")

        for w in RETURN_WINDOWS:
            result = compare_groups(ins_w, ins_wo, f'alpha_{w}d',
                                    'w/ options', 'w/o options')
            if result:
                sig = "***" if result['p'] < 0.01 else ("**" if result['p'] < 0.05 else ("*" if result['p'] < 0.1 else ""))
                log(f"  {w:>5}d  {result['mean_a']:>+9.2f}%  {result['mean_b']:>+11.2f}%  "
                    f"{result['diff']:>+7.2f}%  {result['p']:>8.4f}{sig}")

    # =================================================================
    # DEEP DIVE: ±20 day window with sub-filters
    # =================================================================
    section("DEEP DIVE: ±20 DAY WINDOW WITH PHASE 3 FILTERS")

    opt_w, opt_wo, ins_w, ins_wo = find_coincidences(
        options_df, insider_df, 20
    )

    # Sub-filter 1: C-suite insiders only
    log(f"\n  --- C-SUITE INSIDER BUYING + OPTIONS ---")
    ins_csuite_w = ins_w[ins_w['has_csuite'] == 1]
    ins_csuite_wo = ins_wo[ins_wo['has_csuite'] == 1]

    for line in compute_stats(ins_csuite_w, 'alpha_', "C-SUITE + OPTIONS SPIKE"):
        log(line)
    for line in compute_stats(ins_csuite_wo, 'alpha_', "C-SUITE ALONE"):
        log(line)

    # Sub-filter 2: Large insider purchases (>$250K)
    log(f"\n  --- LARGE INSIDER PURCHASES ($250K+) + OPTIONS ---")
    ins_large_w = ins_w[ins_w['total_dollars'] >= 250000]
    ins_large_wo = ins_wo[ins_wo['total_dollars'] >= 250000]

    for line in compute_stats(ins_large_w, 'alpha_', "LARGE BUY ($250K+) + OPTIONS SPIKE"):
        log(line)
    for line in compute_stats(ins_large_wo, 'alpha_', "LARGE BUY ($250K+) ALONE"):
        log(line)

    # Sub-filter 3: Options were CALL-heavy (worst options sub-signal)
    log(f"\n  --- CALL-HEAVY OPTIONS (C/P >= 1.25) + INSIDER ---")
    opt_call_w = opt_w[opt_w['cp_ratio'] >= 1.25]
    opt_call_wo = opt_wo[opt_wo['cp_ratio'] >= 1.25]

    for line in compute_stats(opt_call_w, 'alpha_', "CALL-HEAVY + INSIDER"):
        log(line)
    for line in compute_stats(opt_call_wo, 'alpha_', "CALL-HEAVY ALONE"):
        log(line)

    # Sub-filter 4: Options on higher-quality stocks ($20+)
    log(f"\n  --- QUALITY STOCKS ($20+) OPTIONS + INSIDER ---")
    opt_quality_w = opt_w[opt_w['underlying_price'] >= 20]
    opt_quality_wo = opt_wo[opt_wo['underlying_price'] >= 20]

    for line in compute_stats(opt_quality_w, 'alpha_', "$20+ STOCK + OPTIONS + INSIDER"):
        log(line)
    for line in compute_stats(opt_quality_wo, 'alpha_', "$20+ STOCK + OPTIONS ALONE"):
        log(line)

    # Sub-filter 5: Multi-insider clusters (3+ insiders)
    log(f"\n  --- MULTI-INSIDER CLUSTERS (3+) + OPTIONS ---")
    ins_multi_w = ins_w[ins_w['num_insiders'] >= 3]
    ins_multi_wo = ins_wo[ins_wo['num_insiders'] >= 3]

    for line in compute_stats(ins_multi_w, 'alpha_', "3+ INSIDERS + OPTIONS SPIKE"):
        log(line)
    for line in compute_stats(ins_multi_wo, 'alpha_', "3+ INSIDERS ALONE"):
        log(line)

    # =================================================================
    # THE BIG QUESTION: TIMING ASYMMETRY
    # =================================================================
    section("TIMING ANALYSIS: WHO COMES FIRST?")
    log("  Does it matter whether insiders buy BEFORE or AFTER the options spike?")

    # For ±20 day window, split by timing
    opt_dates = options_df.set_index(['ticker', 'signal_dt'])
    ins_dates = insider_df.set_index(['ticker', 'signal_dt'])

    insider_first = []  # insider buys, then options spike follows
    options_first = []  # options spike, then insider buys

    for idx, row in options_df.iterrows():
        tk = row['ticker']
        opt_dt = row['signal_dt']
        matching_ins = insider_df[
            (insider_df['ticker'] == tk) &
            (abs((insider_df['signal_dt'] - opt_dt).dt.days) <= 30)
        ]
        if len(matching_ins) > 0:
            for _, ins_row in matching_ins.iterrows():
                ins_dt = ins_row['signal_dt']
                delta = (opt_dt - ins_dt).days
                if delta > 0:
                    # Insider bought first, options spike came after
                    insider_first.append(row)
                elif delta < 0:
                    # Options spike first, insider bought after
                    options_first.append(row)
                # delta == 0: same day, skip for timing analysis

    if insider_first:
        df_ins_first = pd.DataFrame(insider_first)
        for line in compute_stats(df_ins_first, 'alpha_',
                                  "INSIDER BOUGHT FIRST → then options spike"):
            log(line)

    if options_first:
        df_opt_first = pd.DataFrame(options_first)
        for line in compute_stats(df_opt_first, 'alpha_',
                                  "OPTIONS SPIKE FIRST → then insider bought"):
            log(line)

    if insider_first and options_first:
        log(f"\n  Timing comparison (20d alpha):")
        df_if = pd.DataFrame(insider_first)
        df_of = pd.DataFrame(options_first)
        result = compare_groups(df_if, df_of, 'alpha_20d',
                                'insider first', 'options first')
        if result:
            log(f"    Insider first: {result['mean_a']:+.2f}% ({result['n_a']} events)")
            log(f"    Options first: {result['mean_b']:+.2f}% ({result['n_b']} events)")
            log(f"    Difference: {result['diff']:+.2f}%, p={result['p']:.4f}")


# =============================================================================
# VERDICT
# =============================================================================

def verdict():
    section("PHASE 4 VERDICT — CROSS-SIGNAL SUMMARY")
    log("  KEY QUESTIONS ANSWERED:")
    log("  1. Does insider buying save options volume events?")
    log("  2. Does options volume contaminate the insider signal?")
    log("  3. Does timing (who goes first) matter?")
    log("  4. Do sub-filters (C-suite, large buys, call-heavy) change the story?")
    log("")
    log("  ACTIONABLE OUTPUTS:")
    log("  - Whether to add insider data as a filter to the options scanner")
    log("  - Whether to add options volume as a filter to the insider scanner")
    log("  - Specific conditions for cross-signal alerts")


# =============================================================================
# MAIN
# =============================================================================

def main():
    start_time = time.time()

    log("=" * 70)
    log("  OPTIONS VOLUME BACKTEST — Phase 4: Cross-Signal Overlay")
    log(f"  Run date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    log("=" * 70)

    options_df = load_options_data()
    insider_df = load_insider_data()

    if insider_df is None:
        return

    analyze_cross_signal(options_df, insider_df)
    verdict()

    elapsed = time.time() - start_time
    log(f"\n  Total runtime: {elapsed:.1f} seconds")
    log(f"  Results file: {OUTPUT_TXT}")

    with open(OUTPUT_TXT, 'w') as f:
        f.write('\n'.join(log_lines))
    log(f"  Output saved to {OUTPUT_TXT}")


if __name__ == "__main__":
    main()
