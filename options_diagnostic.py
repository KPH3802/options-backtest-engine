#!/usr/bin/env python3
"""
Options Signal Diagnostic
===========================
Phase 1: Understand the data before backtesting.
Profiles options_signals.db for signal distributions,
threshold analysis, and patterns.

Usage:
  cd ~/Desktop/Claude_Programs/Trading_Programs
  python3 options_diagnostic.py
"""

import sqlite3
import os
import sys
from datetime import datetime


DB_PATH = "options_signals.db"


def section(title):
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}")


def run():
    if not os.path.exists(DB_PATH):
        print(f"ERROR: {DB_PATH} not found. Run options_extract.py first.")
        return

    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    # ============================================================
    # SECTION 1: DATABASE OVERVIEW
    # ============================================================
    section("1. DATABASE OVERVIEW")

    c.execute("SELECT COUNT(*) FROM daily_aggregates")
    total = c.fetchone()[0]
    c.execute("SELECT COUNT(DISTINCT data_date) FROM daily_aggregates")
    days = c.fetchone()[0]
    c.execute("SELECT COUNT(DISTINCT symbol) FROM daily_aggregates")
    symbols = c.fetchone()[0]
    c.execute("SELECT MIN(data_date), MAX(data_date) FROM daily_aggregates")
    d_min, d_max = c.fetchone()

    print(f"  Total records:    {total:,}")
    print(f"  Trading days:     {days:,}")
    print(f"  Unique symbols:   {symbols:,}")
    print(f"  Date range:       {d_min} to {d_max}")
    print(f"  Avg symbols/day:  {total/days:,.0f}")

    # ============================================================
    # SECTION 2: VOL/OI RATIO DISTRIBUTION
    # ============================================================
    section("2. VOL/OI RATIO DISTRIBUTION")
    print("  How many events at each threshold?")
    print()

    thresholds = [0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 50.0]

    # Only count stocks with meaningful activity
    min_vol = 500
    min_oi = 100

    print(f"  (Filters: total_volume >= {min_vol}, total_oi >= {min_oi})")
    print()
    print(f"  {'Threshold':>10}  {'Events':>10}  {'Per Day':>8}  {'% of Total':>10}")
    print(f"  {'-'*10}  {'-'*10}  {'-'*8}  {'-'*10}")

    c.execute("""SELECT COUNT(*) FROM daily_aggregates
                 WHERE total_volume >= ? AND total_oi >= ?""",
              (min_vol, min_oi))
    base_count = c.fetchone()[0]

    for thresh in thresholds:
        c.execute("""SELECT COUNT(*) FROM daily_aggregates
                     WHERE vol_oi_ratio >= ?
                     AND total_volume >= ? AND total_oi >= ?""",
                  (thresh, min_vol, min_oi))
        count = c.fetchone()[0]
        per_day = count / days if days > 0 else 0
        pct = (count / base_count * 100) if base_count > 0 else 0
        print(f"  {thresh:>10.1f}  {count:>10,}  {per_day:>8.1f}  {pct:>9.1f}%")

    # ============================================================
    # SECTION 3: CALL/PUT VOLUME RATIO DISTRIBUTION
    # ============================================================
    section("3. CALL/PUT VOLUME RATIO DISTRIBUTION")
    print("  Extreme call or put skew events")
    print()
    print(f"  (Filters: total_volume >= {min_vol}, total_oi >= {min_oi})")
    print()

    cp_thresholds = [
        ("Heavy Put (CP < 0.3)", "call_put_vol_ratio < 0.3"),
        ("Put Skew (CP < 0.5)", "call_put_vol_ratio < 0.5"),
        ("Balanced (0.5-2.0)", "call_put_vol_ratio BETWEEN 0.5 AND 2.0"),
        ("Call Skew (CP > 2.0)", "call_put_vol_ratio > 2.0"),
        ("Heavy Call (CP > 3.0)", "call_put_vol_ratio > 3.0"),
        ("Extreme Call (CP > 5.0)", "call_put_vol_ratio > 5.0"),
        ("Massive Call (CP > 10.0)", "call_put_vol_ratio > 10.0"),
    ]

    print(f"  {'Category':<25}  {'Events':>10}  {'Per Day':>8}")
    print(f"  {'-'*25}  {'-'*10}  {'-'*8}")

    for label, condition in cp_thresholds:
        c.execute(f"""SELECT COUNT(*) FROM daily_aggregates
                      WHERE {condition}
                      AND call_put_vol_ratio IS NOT NULL
                      AND total_volume >= ? AND total_oi >= ?""",
                  (min_vol, min_oi))
        count = c.fetchone()[0]
        per_day = count / days if days > 0 else 0
        print(f"  {label:<25}  {count:>10,}  {per_day:>8.1f}")

    # ============================================================
    # SECTION 4: COMBINED SIGNALS - VOL/OI + CALL SKEW
    # ============================================================
    section("4. COMBINED SIGNALS: HIGH VOL/OI + DIRECTIONAL SKEW")
    print("  The money zone: unusual volume that's also directionally biased")
    print()

    combos = [
        ("Vol/OI>3 + Call Heavy (CP>3)", "vol_oi_ratio > 3 AND call_put_vol_ratio > 3"),
        ("Vol/OI>3 + Put Heavy (CP<0.3)", "vol_oi_ratio > 3 AND call_put_vol_ratio < 0.3"),
        ("Vol/OI>5 + Call Heavy (CP>3)", "vol_oi_ratio > 5 AND call_put_vol_ratio > 3"),
        ("Vol/OI>5 + Put Heavy (CP<0.3)", "vol_oi_ratio > 5 AND call_put_vol_ratio < 0.3"),
        ("Vol/OI>10 + Call Heavy (CP>5)", "vol_oi_ratio > 10 AND call_put_vol_ratio > 5"),
        ("Vol/OI>10 + Put Heavy (CP<0.2)", "vol_oi_ratio > 10 AND call_put_vol_ratio < 0.2"),
    ]

    print(f"  {'Signal':<40}  {'Events':>8}  {'Per Day':>8}")
    print(f"  {'-'*40}  {'-'*8}  {'-'*8}")

    for label, condition in combos:
        c.execute(f"""SELECT COUNT(*) FROM daily_aggregates
                      WHERE {condition}
                      AND call_put_vol_ratio IS NOT NULL
                      AND total_volume >= ? AND total_oi >= ?""",
                  (min_vol, min_oi))
        count = c.fetchone()[0]
        per_day = count / days if days > 0 else 0
        print(f"  {label:<40}  {count:>8,}  {per_day:>8.1f}")

    # ============================================================
    # SECTION 5: IV DISTRIBUTION
    # ============================================================
    section("5. IMPLIED VOLATILITY DISTRIBUTION")
    print()

    c.execute("""SELECT
                   COUNT(CASE WHEN avg_iv < 0.3 THEN 1 END) as low,
                   COUNT(CASE WHEN avg_iv BETWEEN 0.3 AND 0.5 THEN 1 END) as med,
                   COUNT(CASE WHEN avg_iv BETWEEN 0.5 AND 1.0 THEN 1 END) as high,
                   COUNT(CASE WHEN avg_iv BETWEEN 1.0 AND 2.0 THEN 1 END) as vhigh,
                   COUNT(CASE WHEN avg_iv > 2.0 THEN 1 END) as extreme
                 FROM daily_aggregates
                 WHERE avg_iv IS NOT NULL AND avg_iv > 0
                 AND total_volume >= ? AND total_oi >= ?""",
              (min_vol, min_oi))
    row = c.fetchone()
    labels = ["IV < 30%", "IV 30-50%", "IV 50-100%", "IV 100-200%", "IV > 200%"]
    print(f"  {'Category':<15}  {'Events':>10}")
    print(f"  {'-'*15}  {'-'*10}")
    for label, count in zip(labels, row):
        print(f"  {label:<15}  {count:>10,}")

    # ============================================================
    # SECTION 6: VOLUME CONCENTRATION BY TICKER
    # ============================================================
    section("6. TOP 20 TICKERS BY SIGNAL FREQUENCY (Vol/OI > 3)")
    print()

    c.execute("""SELECT symbol, COUNT(*) as signal_days,
                        ROUND(AVG(vol_oi_ratio), 2) as avg_ratio,
                        ROUND(AVG(total_volume), 0) as avg_vol,
                        ROUND(AVG(underlying_price), 2) as avg_price
                 FROM daily_aggregates
                 WHERE vol_oi_ratio > 3
                 AND total_volume >= ? AND total_oi >= ?
                 GROUP BY symbol
                 ORDER BY signal_days DESC
                 LIMIT 20""", (min_vol, min_oi))

    print(f"  {'Symbol':<8}  {'Days':>6}  {'Avg V/OI':>8}  {'Avg Vol':>10}  {'Avg Price':>10}")
    print(f"  {'-'*8}  {'-'*6}  {'-'*8}  {'-'*10}  {'-'*10}")
    for row in c.fetchall():
        print(f"  {row[0]:<8}  {row[1]:>6}  {row[2]:>8.2f}  {row[3]:>10,.0f}  {row[4]:>10.2f}")

    # ============================================================
    # SECTION 7: TIME PATTERNS
    # ============================================================
    section("7. SIGNAL FREQUENCY BY YEAR-MONTH (Vol/OI > 3)")
    print()

    c.execute("""SELECT substr(data_date,1,4) as year,
                        COUNT(*) as signals,
                        COUNT(DISTINCT data_date) as trading_days,
                        ROUND(COUNT(*) * 1.0 / COUNT(DISTINCT data_date), 1) as per_day
                 FROM daily_aggregates
                 WHERE vol_oi_ratio > 3
                 AND total_volume >= ? AND total_oi >= ?
                 GROUP BY year
                 ORDER BY year""", (min_vol, min_oi))

    print(f"  {'Year':<6}  {'Signals':>8}  {'Days':>6}  {'Per Day':>8}")
    print(f"  {'-'*6}  {'-'*8}  {'-'*6}  {'-'*8}")
    for row in c.fetchall():
        print(f"  {row[0]:<6}  {row[1]:>8,}  {row[2]:>6}  {row[3]:>8.1f}")

    # ============================================================
    # SECTION 8: DAY OF WEEK PATTERNS
    # ============================================================
    section("8. SIGNAL FREQUENCY BY DAY OF WEEK (Vol/OI > 3)")
    print()

    # SQLite strftime %w: 0=Sunday, 1=Monday, ... 6=Saturday
    c.execute("""SELECT
                   CASE CAST(strftime('%w', data_date) AS INTEGER)
                     WHEN 0 THEN 'Sunday'
                     WHEN 1 THEN 'Monday'
                     WHEN 2 THEN 'Tuesday'
                     WHEN 3 THEN 'Wednesday'
                     WHEN 4 THEN 'Thursday'
                     WHEN 5 THEN 'Friday'
                     WHEN 6 THEN 'Saturday'
                   END as day_name,
                   COUNT(*) as signals,
                   COUNT(DISTINCT data_date) as days_count,
                   ROUND(COUNT(*) * 1.0 / COUNT(DISTINCT data_date), 1) as per_day
                 FROM daily_aggregates
                 WHERE vol_oi_ratio > 3
                 AND total_volume >= ? AND total_oi >= ?
                 GROUP BY strftime('%w', data_date)
                 ORDER BY CAST(strftime('%w', data_date) AS INTEGER)""",
              (min_vol, min_oi))

    print(f"  {'Day':<12}  {'Signals':>8}  {'Days':>6}  {'Per Day':>8}")
    print(f"  {'-'*12}  {'-'*8}  {'-'*6}  {'-'*8}")
    for row in c.fetchall():
        print(f"  {row[0]:<12}  {row[1]:>8,}  {row[2]:>6}  {row[3]:>8.1f}")

    # ============================================================
    # SECTION 9: MONTHLY OPEX PATTERN
    # ============================================================
    section("9. OPEX WEEK vs NON-OPEX (3rd Friday effect)")
    print("  Does unusual activity cluster around options expiration?")
    print()

    # 3rd Friday is day 15-21 of month
    c.execute("""SELECT
                   CASE
                     WHEN CAST(strftime('%d', data_date) AS INTEGER) BETWEEN 13 AND 21
                     THEN 'OPEX week (13th-21st)'
                     ELSE 'Non-OPEX'
                   END as period,
                   COUNT(*) as signals,
                   COUNT(DISTINCT data_date) as days_count,
                   ROUND(COUNT(*) * 1.0 / COUNT(DISTINCT data_date), 1) as per_day
                 FROM daily_aggregates
                 WHERE vol_oi_ratio > 3
                 AND total_volume >= ? AND total_oi >= ?
                 GROUP BY period
                 ORDER BY period""", (min_vol, min_oi))

    print(f"  {'Period':<25}  {'Signals':>8}  {'Days':>6}  {'Per Day':>8}")
    print(f"  {'-'*25}  {'-'*8}  {'-'*6}  {'-'*8}")
    for row in c.fetchall():
        print(f"  {row[0]:<25}  {row[1]:>8,}  {row[2]:>6}  {row[3]:>8.1f}")

    # ============================================================
    # SECTION 10: PRICE BUCKET ANALYSIS
    # ============================================================
    section("10. SIGNAL DISTRIBUTION BY STOCK PRICE")
    print("  Where does unusual activity concentrate?")
    print()

    price_buckets = [
        ("Under $5 (penny)", "underlying_price < 5"),
        ("$5-$20 (small)", "underlying_price BETWEEN 5 AND 20"),
        ("$20-$50 (mid)", "underlying_price BETWEEN 20 AND 50"),
        ("$50-$100 (large)", "underlying_price BETWEEN 50 AND 100"),
        ("$100-$500 (mega)", "underlying_price BETWEEN 100 AND 500"),
        ("Over $500", "underlying_price > 500"),
    ]

    print(f"  {'Price Bucket':<25}  {'Events':>8}  {'Avg V/OI':>8}  {'Pct':>6}")
    print(f"  {'-'*25}  {'-'*8}  {'-'*8}  {'-'*6}")

    c.execute("""SELECT COUNT(*) FROM daily_aggregates
                 WHERE vol_oi_ratio > 3
                 AND total_volume >= ? AND total_oi >= ?""",
              (min_vol, min_oi))
    total_signals = c.fetchone()[0]

    for label, condition in price_buckets:
        c.execute(f"""SELECT COUNT(*), ROUND(AVG(vol_oi_ratio), 2)
                      FROM daily_aggregates
                      WHERE vol_oi_ratio > 3
                      AND {condition}
                      AND total_volume >= ? AND total_oi >= ?""",
                  (min_vol, min_oi))
        count, avg_ratio = c.fetchone()
        pct = (count / total_signals * 100) if total_signals > 0 else 0
        avg_ratio = avg_ratio or 0
        print(f"  {label:<25}  {count:>8,}  {avg_ratio:>8.2f}  {pct:>5.1f}%")

    # ============================================================
    # SECTION 11: SAMPLE RECENT SIGNALS
    # ============================================================
    section("11. SAMPLE SIGNALS (Most Recent Vol/OI > 5)")
    print()

    c.execute("""SELECT data_date, symbol, underlying_price,
                        total_volume, total_oi, vol_oi_ratio,
                        call_put_vol_ratio, avg_iv
                 FROM daily_aggregates
                 WHERE vol_oi_ratio > 5
                 AND total_volume >= ? AND total_oi >= ?
                 ORDER BY data_date DESC
                 LIMIT 20""", (min_vol, min_oi))

    print(f"  {'Date':<12} {'Sym':<7} {'Price':>7} {'Volume':>9} {'OI':>8} "
          f"{'V/OI':>6} {'C/P':>6} {'IV':>6}")
    print(f"  {'-'*12} {'-'*7} {'-'*7} {'-'*9} {'-'*8} "
          f"{'-'*6} {'-'*6} {'-'*6}")
    for row in c.fetchall():
        cp = f"{row[6]:.2f}" if row[6] else "  N/A"
        iv = f"{row[7]:.2f}" if row[7] else "  N/A"
        print(f"  {row[0]:<12} {row[1]:<7} {row[2]:>7.2f} {row[3]:>9,} {row[4]:>8,} "
              f"{row[5]:>6.2f} {cp:>6} {iv:>6}")

    # ============================================================
    # SUMMARY
    # ============================================================
    section("SUMMARY & BACKTEST READINESS")

    c.execute("""SELECT COUNT(*) FROM daily_aggregates
                 WHERE vol_oi_ratio > 3
                 AND total_volume >= ? AND total_oi >= ?""",
              (min_vol, min_oi))
    testable_3 = c.fetchone()[0]

    c.execute("""SELECT COUNT(*) FROM daily_aggregates
                 WHERE vol_oi_ratio > 5
                 AND total_volume >= ? AND total_oi >= ?""",
              (min_vol, min_oi))
    testable_5 = c.fetchone()[0]

    c.execute("""SELECT COUNT(*) FROM daily_aggregates
                 WHERE vol_oi_ratio > 10
                 AND total_volume >= ? AND total_oi >= ?""",
              (min_vol, min_oi))
    testable_10 = c.fetchone()[0]

    print()
    print(f"  Backtest-ready signal events:")
    print(f"    Vol/OI > 3:   {testable_3:>8,} events  ({testable_3/days:.1f}/day)")
    print(f"    Vol/OI > 5:   {testable_5:>8,} events  ({testable_5/days:.1f}/day)")
    print(f"    Vol/OI > 10:  {testable_10:>8,} events  ({testable_10/days:.1f}/day)")
    print()
    print(f"  Statistical power assessment:")
    if testable_5 > 5000:
        print(f"    Vol/OI > 5 has {testable_5:,} events — EXCELLENT for backtesting")
    elif testable_5 > 1000:
        print(f"    Vol/OI > 5 has {testable_5:,} events — GOOD for backtesting")
    else:
        print(f"    Vol/OI > 5 has {testable_5:,} events — may need more data")

    if testable_10 > 1000:
        print(f"    Vol/OI > 10 has {testable_10:,} events — GOOD for tiered analysis")
    elif testable_10 > 200:
        print(f"    Vol/OI > 10 has {testable_10:,} events — ADEQUATE for tiered analysis")
    else:
        print(f"    Vol/OI > 10 has {testable_10:,} events — thin, add more years")

    print(f"\n  Recommendation: {'Ready for backtest' if testable_5 > 1000 else 'Add more years first'}")

    conn.close()


if __name__ == "__main__":
    run()
