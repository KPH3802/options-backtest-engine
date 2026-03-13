#!/usr/bin/env python3
"""
Options Data Extractor
========================
Processes DiscountOptionsData CSVs one month at a time.
Aggregates raw option-level data into compact stock-level daily summaries.

Workflow:
  1. Download one month from iCloud
  2. Run: python3 options_extract.py <folder_path>
  3. Let iCloud reclaim the month
  4. Repeat for next month

Each day compresses from ~200MB raw to ~1-2MB in the database.

Usage:
  cd ~/Desktop/Claude_Programs/Trading_Programs
  python3 options_extract.py discount_options_data/2024/2024January
  python3 options_extract.py discount_options_data/2024/DG_2024April

The script auto-detects folder naming conventions and skips already-processed dates.

Output: options_signals.db in current working directory
"""

import os
import sys
import csv
import sqlite3
import time
from datetime import datetime
from collections import defaultdict


# ============================================================
# CONFIGURATION
# ============================================================

DB_PATH = "options_signals.db"

# Minimum thresholds to store a record (skip zero-activity tickers)
MIN_TOTAL_VOLUME = 10       # At least 10 contracts traded
MIN_OPEN_INTEREST = 10      # At least some OI exists

# CSV chunk size for memory management
CHUNK_SIZE = 50000


# ============================================================
# DATABASE SETUP
# ============================================================

def init_database(db_path):
    """Create tables if they don't exist."""
    conn = sqlite3.connect(db_path)
    c = conn.cursor()

    # Daily stock-level aggregates
    c.execute("""
        CREATE TABLE IF NOT EXISTS daily_aggregates (
            data_date       TEXT NOT NULL,
            symbol          TEXT NOT NULL,
            underlying_price REAL,
            call_volume     INTEGER DEFAULT 0,
            put_volume      INTEGER DEFAULT 0,
            total_volume    INTEGER DEFAULT 0,
            call_oi         INTEGER DEFAULT 0,
            put_oi          INTEGER DEFAULT 0,
            total_oi        INTEGER DEFAULT 0,
            vol_oi_ratio    REAL,
            call_put_vol_ratio REAL,
            avg_iv          REAL,
            max_iv          REAL,
            num_contracts   INTEGER DEFAULT 0,
            num_active      INTEGER DEFAULT 0,
            PRIMARY KEY (data_date, symbol)
        )
    """)

    # Track which files have been processed
    c.execute("""
        CREATE TABLE IF NOT EXISTS processed_files (
            filename    TEXT PRIMARY KEY,
            processed_at TEXT,
            rows_read   INTEGER,
            symbols_found INTEGER
        )
    """)

    # Index for fast lookups
    c.execute("""
        CREATE INDEX IF NOT EXISTS idx_daily_date
        ON daily_aggregates(data_date)
    """)
    c.execute("""
        CREATE INDEX IF NOT EXISTS idx_daily_symbol
        ON daily_aggregates(symbol)
    """)
    c.execute("""
        CREATE INDEX IF NOT EXISTS idx_daily_vol_oi
        ON daily_aggregates(vol_oi_ratio)
    """)

    conn.commit()
    return conn


# ============================================================
# CSV PROCESSING
# ============================================================

def process_csv_file(filepath, conn):
    """Process one CSV file into daily_aggregates."""
    filename = os.path.basename(filepath)

    # Check if already processed
    c = conn.cursor()
    c.execute("SELECT 1 FROM processed_files WHERE filename = ?", (filename,))
    if c.fetchone():
        print(f"    SKIP (already processed): {filename}")
        return 0, 0

    # Accumulators: {(date, symbol): {metrics}}
    accum = defaultdict(lambda: {
        'underlying_price': None,
        'call_volume': 0, 'put_volume': 0,
        'call_oi': 0, 'put_oi': 0,
        'iv_sum': 0.0, 'iv_count': 0,
        'max_iv': 0.0,
        'num_contracts': 0,
        'num_active': 0,  # contracts with volume > 0
    })

    rows_read = 0
    errors = 0

    try:
        with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
            reader = csv.DictReader(f)

            for row in reader:
                rows_read += 1

                try:
                    symbol = row.get('Symbol', '').strip()
                    data_date = row.get('DataDate', '').strip()
                    put_call = row.get('PutCall', '').strip().lower()

                    if not symbol or not data_date:
                        continue

                    # Parse numeric fields safely
                    volume = safe_int(row.get('Volume', 0))
                    oi = safe_int(row.get('OpenInterest', 0))
                    iv = safe_float(row.get('ImpliedVolatility', 0))
                    price = safe_float(row.get('UnderlyingPrice', 0))

                    key = (data_date, symbol)
                    rec = accum[key]

                    # Set underlying price (take first non-zero)
                    if rec['underlying_price'] is None and price > 0:
                        rec['underlying_price'] = price

                    # Accumulate by put/call
                    if put_call == 'call':
                        rec['call_volume'] += volume
                        rec['call_oi'] += oi
                    elif put_call == 'put':
                        rec['put_volume'] += volume
                        rec['put_oi'] += oi

                    # IV tracking
                    if iv > 0:
                        rec['iv_sum'] += iv
                        rec['iv_count'] += 1
                        if iv > rec['max_iv']:
                            rec['max_iv'] = iv

                    rec['num_contracts'] += 1
                    if volume > 0:
                        rec['num_active'] += 1

                except (ValueError, KeyError, TypeError):
                    errors += 1
                    continue

    except FileNotFoundError:
        print(f"    FILE NOT FOUND (iCloud stub?): {filename}")
        return 0, 0
    except PermissionError:
        print(f"    PERMISSION ERROR: {filename}")
        return 0, 0

    # Write to database
    symbols_stored = 0
    batch = []

    for (data_date, symbol), rec in accum.items():
        total_vol = rec['call_volume'] + rec['put_volume']
        total_oi = rec['call_oi'] + rec['put_oi']

        # Skip inactive tickers
        if total_vol < MIN_TOTAL_VOLUME and total_oi < MIN_OPEN_INTEREST:
            continue

        vol_oi = total_vol / total_oi if total_oi > 0 else None
        cp_ratio = (rec['call_volume'] / rec['put_volume']
                    if rec['put_volume'] > 0 else None)
        avg_iv = (rec['iv_sum'] / rec['iv_count']
                  if rec['iv_count'] > 0 else None)

        batch.append((
            data_date, symbol, rec['underlying_price'],
            rec['call_volume'], rec['put_volume'], total_vol,
            rec['call_oi'], rec['put_oi'], total_oi,
            vol_oi, cp_ratio, avg_iv, rec['max_iv'],
            rec['num_contracts'], rec['num_active']
        ))
        symbols_stored += 1

    if batch:
        c.executemany("""
            INSERT OR REPLACE INTO daily_aggregates
            (data_date, symbol, underlying_price,
             call_volume, put_volume, total_volume,
             call_oi, put_oi, total_oi,
             vol_oi_ratio, call_put_vol_ratio, avg_iv, max_iv,
             num_contracts, num_active)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, batch)

    # Record that we processed this file
    c.execute("""
        INSERT OR REPLACE INTO processed_files
        (filename, processed_at, rows_read, symbols_found)
        VALUES (?, ?, ?, ?)
    """, (filename, datetime.now().isoformat(), rows_read, symbols_stored))

    conn.commit()

    return rows_read, symbols_stored


def safe_int(val):
    """Parse int safely, return 0 on failure."""
    if val is None or val == '':
        return 0
    try:
        return int(float(str(val).strip().replace(',', '')))
    except (ValueError, TypeError):
        return 0


def safe_float(val):
    """Parse float safely, return 0.0 on failure."""
    if val is None or val == '':
        return 0.0
    try:
        return float(str(val).strip().replace(',', ''))
    except (ValueError, TypeError):
        return 0.0


# ============================================================
# FOLDER PROCESSING
# ============================================================

def find_csv_files(folder_path):
    """Find all CSV files in a folder, sorted by name."""
    if not os.path.isdir(folder_path):
        print(f"ERROR: Not a directory: {folder_path}")
        return []

    csvs = []
    for f in sorted(os.listdir(folder_path)):
        if f.lower().endswith('.csv') and not f.startswith('.'):
            csvs.append(os.path.join(folder_path, f))
    return csvs


def process_folder(folder_path, conn):
    """Process all CSVs in a month folder, or all month subfolders in a year folder."""
    csv_files = find_csv_files(folder_path)

    # If no CSVs found directly, check if this is a year folder with month subfolders
    if not csv_files:
        subfolders = sorted([
            os.path.join(folder_path, d)
            for d in os.listdir(folder_path)
            if os.path.isdir(os.path.join(folder_path, d)) and not d.startswith('.')
        ])
        if subfolders:
            print(f"  Year folder detected — processing {len(subfolders)} month subfolders")
            for subfolder in subfolders:
                process_folder(subfolder, conn)
            return
        print(f"  No CSV files found in {folder_path}")
        return

    folder_name = os.path.basename(folder_path)
    print(f"\n  Processing: {folder_name}")
    print(f"  Files found: {len(csv_files)}")
    print(f"  {'-' * 60}")

    total_rows = 0
    total_symbols = 0
    files_processed = 0
    files_skipped = 0

    for i, csv_path in enumerate(csv_files):
        fname = os.path.basename(csv_path)
        t0 = time.time()

        rows, symbols = process_csv_file(csv_path, conn)

        elapsed = time.time() - t0

        if rows > 0:
            files_processed += 1
            total_rows += rows
            total_symbols += symbols
            print(f"    [{i+1}/{len(csv_files)}] {fname}: "
                  f"{rows:,} rows → {symbols:,} symbols  "
                  f"({elapsed:.1f}s)")
        else:
            files_skipped += 1

    print(f"\n  Summary for {folder_name}:")
    print(f"    Files processed: {files_processed}")
    print(f"    Files skipped:   {files_skipped}")
    print(f"    Total rows read: {total_rows:,}")
    print(f"    Symbols stored:  {total_symbols:,}")


# ============================================================
# DATABASE STATS
# ============================================================

def show_stats(conn):
    """Show current database statistics."""
    c = conn.cursor()

    c.execute("SELECT COUNT(*) FROM daily_aggregates")
    total_records = c.fetchone()[0]

    c.execute("SELECT COUNT(DISTINCT data_date) FROM daily_aggregates")
    total_days = c.fetchone()[0]

    c.execute("SELECT COUNT(DISTINCT symbol) FROM daily_aggregates")
    total_symbols = c.fetchone()[0]

    c.execute("SELECT MIN(data_date), MAX(data_date) FROM daily_aggregates")
    date_range = c.fetchone()

    c.execute("SELECT COUNT(*) FROM processed_files")
    files_done = c.fetchone()[0]

    print(f"\n{'=' * 60}")
    print(f"  DATABASE STATUS: {DB_PATH}")
    print(f"{'=' * 60}")
    print(f"  Total records:  {total_records:,}")
    print(f"  Trading days:   {total_days:,}")
    print(f"  Unique symbols: {total_symbols:,}")
    print(f"  Date range:     {date_range[0]} to {date_range[1]}")
    print(f"  Files processed: {files_done}")

    # DB file size
    db_size = os.path.getsize(DB_PATH) / (1024 * 1024)
    print(f"  Database size:  {db_size:.1f} MB")

    # Top 10 dates by unusual volume
    print(f"\n  Top 10 highest Vol/OI ratios (recent):")
    c.execute("""
        SELECT data_date, symbol, total_volume, total_oi,
               vol_oi_ratio, underlying_price
        FROM daily_aggregates
        WHERE vol_oi_ratio IS NOT NULL
          AND total_volume >= 1000
          AND total_oi >= 100
        ORDER BY vol_oi_ratio DESC
        LIMIT 10
    """)
    print(f"  {'Date':<12} {'Symbol':<8} {'Volume':>10} {'OI':>10} "
          f"{'Vol/OI':>8} {'Price':>8}")
    for row in c.fetchall():
        print(f"  {row[0]:<12} {row[1]:<8} {row[2]:>10,} {row[3]:>10,} "
              f"{row[4]:>8.2f} {row[5]:>8.2f}")


# ============================================================
# MAIN
# ============================================================

def main():
    if len(sys.argv) < 2:
        print("=" * 60)
        print("  Options Data Extractor")
        print("=" * 60)
        print()
        print("  Usage:")
        print("    python3 options_extract.py <month_folder>")
        print("    python3 options_extract.py --status")
        print()
        print("  Examples:")
        print("    python3 options_extract.py discount_options_data/2024/2024January")
        print("    python3 options_extract.py discount_options_data/2024/DG_2024April")
        print()
        print("  Process multiple months:")
        print("    python3 options_extract.py discount_options_data/2024/2024January \\")
        print("      discount_options_data/2024/DG_2024April")
        print()
        print("  The script skips already-processed files automatically.")
        print("  Output: options_signals.db in current directory")
        return

    conn = init_database(DB_PATH)

    if sys.argv[1] == '--status':
        show_stats(conn)
        conn.close()
        return

    print("=" * 60)
    print("  Options Data Extractor")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    t_start = time.time()

    for folder_path in sys.argv[1:]:
        # Handle both absolute and relative paths
        folder_path = os.path.expanduser(folder_path)
        if not os.path.isabs(folder_path):
            folder_path = os.path.abspath(folder_path)

        if os.path.isdir(folder_path):
            process_folder(folder_path, conn)
        else:
            print(f"\n  WARNING: Not a directory: {folder_path}")
            # Check if it's a year folder with month subfolders
            parent = os.path.dirname(folder_path)
            if os.path.isdir(parent):
                print(f"  Did you mean a subfolder of {parent}?")

    elapsed = time.time() - t_start

    show_stats(conn)

    print(f"\n  Total time: {elapsed:.1f}s")
    print(f"\n{'=' * 60}")
    print(f"  COMPLETE: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'=' * 60}")

    conn.close()


if __name__ == "__main__":
    main()
