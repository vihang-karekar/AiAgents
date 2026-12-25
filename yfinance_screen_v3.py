#!/usr/bin/env python3
"""
Screen NSE stocks with yfinance, reproducing a Screener.in-style query. (v3)

What changed from v1:
- Parallel fetching (--workers, default 5) instead of one stock at a time.
- Live progress with a running ETA, printed on every stock.
- Retries with backoff for failed fetches.
- Checkpoints every 50 stocks, so an interrupted run resumes where it stopped.
- The NSE list download has a timeout and browser-like headers.
- yfinance's own warnings are silenced to reduce noise.

Rules (all must pass):
    Market cap > 5000 crore
    ROE > 15%
    ROCE > 15%
    Debt-to-equity < 0.5
    Sales growth (3y CAGR) > 10%
    Profit growth (3y CAGR) > 10%
    Profit after tax (last year) > 0
    Promoter pledge < 5%          (only if pledge.csv is provided)
    Free cash flow (last year) > 0
    Cash from operations (last year) > 0
    P/E < 50
    Current ratio > 1

Notes:
- yfinance usually gives about four annual periods, so growth is a 3-year CAGR, not 5-year.
- Promoter pledge is not in yfinance. Provide pledge.csv (symbol,pledged_pct) to apply it.
- Banks, NBFCs and insurers are excluded by sector.
- yfinance data for Indian stocks is unofficial and sometimes missing or wrong.
  Verify any stock that passes against the company's filings.

Usage:
    python yfinance_screen_v3.py --limit 20                    # quick test
    python yfinance_screen_v3.py --universe ind_nifty500list.csv
    python yfinance_screen_v3.py --universe EQUITY_L.csv --workers 5
    python yfinance_screen_v3.py --universe EQUITY_L.csv --pledge pledge.csv
    python yfinance_screen_v3.py --passed-only --passed-limit 10
    python yfinance_screen_v3.py --fresh                      # ignore today's saved data

Requires: pip install yfinance pandas numpy requests
Outputs go to screen_runs/YYYY-MM-DD/.
"""

import argparse
import datetime as dt
import io
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

logging.getLogger("yfinance").setLevel(logging.ERROR)

CRITERIA = {
    "mcap_cr_min":       5000,
    "roe_min":           15,
    "roce_min":          15,
    "debt_equity_max":   0.5,
    "sales_g_min":       10,
    "profit_g_min":      10,
    "pat_min":           0,
    "pledge_max":        5,
    "fcf_min":           0,
    "cfo_min":           0,
    "pe_max":            50,
    "current_ratio_min": 1,
}

FINANCIAL_PATTERN = re.compile(
    r"bank|finance|financial|insurance|nbfc|asset management|capital market", re.I
)

NSE_EQUITY_LIST = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
NSE_HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"),
    "Accept": "text/csv,*/*",
    "Referer": "https://www.nseindia.com/",
}

CHECKPOINT_EVERY = 50   # save progress every N stocks
MAX_RETRIES = 2         # retries per stock, with backoff


def row_values(stmt, *names):
    """Non-null values of the first matching row, newest first."""
    if stmt is None or stmt.empty:
        return []
    for name in names:
        if name in stmt.index:
            return stmt.loc[name].dropna().tolist()
    return []


def latest(values):
    return values[0] if values else np.nan


def cagr(values):
    """Compound annual growth, oldest to newest. Needs positive endpoints."""
    if len(values) < 2:
        return np.nan
    new, old = values[0], values[-1]
    if new <= 0 or old <= 0:
        return np.nan
    return ((new / old) ** (1 / (len(values) - 1)) - 1) * 100


def safe_div(a, b):
    if pd.isna(a) or pd.isna(b) or b == 0:
        return np.nan
    return a / b


def fetch_metrics(symbol):
    """Pull the raw numbers for one NSE symbol and compute the screen metrics."""
    t = yf.Ticker(f"{symbol}.NS")
    info = t.info or {}
    inc, bal, cf = t.income_stmt, t.balance_sheet, t.cashflow

    revenue = row_values(inc, "Total Revenue")
    net_income = row_values(inc, "Net Income")
    ebit = row_values(inc, "EBIT", "Operating Income")

    total_assets = row_values(bal, "Total Assets")
    current_liab = row_values(bal, "Current Liabilities")
    current_assets = row_values(bal, "Current Assets")
    equity = row_values(bal, "Stockholders Equity", "Total Equity Gross Minority Interest")
    total_debt = row_values(bal, "Total Debt")

    cfo = row_values(cf, "Operating Cash Flow")
    fcf = row_values(cf, "Free Cash Flow")

    mcap = info.get("marketCap")
    mcap_cr = mcap / 1e7 if mcap else np.nan

    pe = info.get("trailingPE")
    if pe is None:
        pe = safe_div(info.get("currentPrice"), info.get("trailingEps"))

    capital_employed = (latest(total_assets) - latest(current_liab)
                        if total_assets and current_liab else np.nan)

    return {
        "symbol": symbol,
        "name": info.get("shortName", symbol),
        "industry": info.get("industry") or "",
        "sector": info.get("sector") or "",
        "mcap_cr": mcap_cr,
        "pe": pe if pe is not None else np.nan,
        "roe": safe_div(latest(net_income), latest(equity)) * 100,
        "roce": safe_div(latest(ebit), capital_employed) * 100,
        "debt_equity": safe_div(latest(total_debt), latest(equity)),
        "sales_g": cagr(revenue),
        "profit_g": cagr(net_income),
        "pat_last": latest(net_income),
        "fcf_last": latest(fcf),
        "cfo_last": latest(cfo),
        "current_ratio": safe_div(latest(current_assets), latest(current_liab)),
    }


def fetch_with_retry(symbol):
    """Returns (row, None) on success or (None, error_dict) on failure."""
    last_error = ""
    for attempt in range(MAX_RETRIES + 1):
        try:
            return fetch_metrics(symbol), None
        except Exception as exc:
            last_error = str(exc)[:120]
            if attempt < MAX_RETRIES:
                time.sleep(2 ** attempt)
    return None, {"symbol": symbol, "error": last_error}


def _read_equity_list(source):
    eq = pd.read_csv(source)
    eq.columns = [c.strip() for c in eq.columns]
    sym_col = next((c for c in eq.columns if c.upper() == "SYMBOL"), None)
    if sym_col is None:
        raise SystemExit("No SYMBOL column found in the universe file.")
    ser_col = next((c for c in eq.columns if c.upper() == "SERIES"), None)
    if ser_col:
        eq = eq[eq[ser_col].astype(str).str.strip() == "EQ"]
    symbols = eq[sym_col].astype(str).str.strip().tolist()
    return list(dict.fromkeys(symbols))   # de-duplicate, keep order


def load_universe(path):
    if path:
        p = Path(path)
        if p.suffix.lower() == ".csv":
            return _read_equity_list(p)
        return [line.strip() for line in p.read_text().splitlines() if line.strip()]

    print("Downloading NSE equity list (20 second timeout)...", flush=True)
    try:
        r = requests.get(NSE_EQUITY_LIST, headers=NSE_HEADERS, timeout=20)
        r.raise_for_status()
        return _read_equity_list(io.StringIO(r.text))
    except Exception as exc:
        raise SystemExit(
            f"Could not download the NSE list ({exc}).\n"
            "Download EQUITY_L.csv from nseindia.com and run again with --universe EQUITY_L.csv"
        )


def load_pledge(path):
    if path is None or not Path(path).exists():
        return None
    p = pd.read_csv(path)
    p["symbol"] = p["symbol"].astype(str).str.strip()
    return dict(zip(p["symbol"], p["pledged_pct"].astype(float)))


def apply_rules(row, pledge_map):
    """Return the list of failed rules for one stock (empty = passed)."""
    c = CRITERIA
    checks = [
        ("mcap_cr",       ">", c["mcap_cr_min"],       "market cap"),
        ("roe",           ">", c["roe_min"],           "ROE"),
        ("roce",          ">", c["roce_min"],          "ROCE"),
        ("debt_equity",   "<", c["debt_equity_max"],   "debt/equity"),
        ("sales_g",       ">", c["sales_g_min"],       "sales growth"),
        ("profit_g",      ">", c["profit_g_min"],      "profit growth"),
        ("pat_last",      ">", c["pat_min"],           "PAT"),
        ("fcf_last",      ">", c["fcf_min"],           "FCF"),
        ("cfo_last",      ">", c["cfo_min"],           "CFO"),
        ("pe",            "<", c["pe_max"],            "P/E"),
        ("current_ratio", ">", c["current_ratio_min"], "current ratio"),
    ]
    ops = {">": lambda a, b: a > b, "<": lambda a, b: a < b}
    fails = []
    for field, op, threshold, label in checks:
        value = row[field]
        if pd.isna(value):
            fails.append(f"missing {label}")
        elif not ops[op](value, threshold):
            fails.append(f"{label} {value:.2f} (need {op} {threshold})")

    if pledge_map is not None:
        pledge = pledge_map.get(row["symbol"])
        if pledge is None:
            fails.append("missing pledge")
        elif pledge >= c["pledge_max"]:
            fails.append(f"pledge {pledge:.2f}% (need < {c['pledge_max']})")
    return fails


def fetch_all(symbols, workers, partial_path):
    """Fetch in parallel, checkpointing as it goes. Resumes from a previous partial run."""
    done_rows = []
    if partial_path.exists():
        prev = pd.read_csv(partial_path)
        done_rows = prev.to_dict("records")
        print(f"Resuming: {len(done_rows)} stocks already fetched in an earlier run.", flush=True)

    done_symbols = {r["symbol"] for r in done_rows}
    todo = [s for s in symbols if s not in done_symbols]
    print(f"Fetching {len(todo)} symbols with {workers} parallel workers.", flush=True)

    rows, errors = list(done_rows), []
    start = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(fetch_with_retry, s): s for s in todo}
        for n, fut in enumerate(as_completed(futures), 1):
            sym = futures[fut]
            row, err = fut.result()
            if row:
                rows.append(row)
            if err:
                errors.append(err)
            elapsed = time.time() - start
            rate = n / elapsed if elapsed > 0 else 0
            eta_min = (len(todo) - n) / rate / 60 if rate > 0 else 0
            status = "ok " if row else "ERR"
            print(f"[{n}/{len(todo)}] {sym:<14} {status}  elapsed {elapsed/60:.1f} min, "
                  f"ETA {eta_min:.1f} min", flush=True)
            if n % CHECKPOINT_EVERY == 0:
                pd.DataFrame(rows).to_csv(partial_path, index=False)

    pd.DataFrame(rows).to_csv(partial_path, index=False)
    return pd.DataFrame(rows), errors


def main():
    parser = argparse.ArgumentParser(description="yfinance screen for NSE stocks (v3).")
    parser.add_argument("--universe", help="EQUITY_L.csv, Nifty list CSV, or a text file of symbols")
    parser.add_argument("--pledge", help="optional CSV with columns symbol,pledged_pct")
    parser.add_argument("--workers", type=int, default=5, help="parallel fetches (default 5; keep at 5 or below)")
    parser.add_argument("--limit", type=int, help="only process the first N symbols (testing)")
    parser.add_argument("--passed-limit", type=int, help="write at most N passed records, sorted by market cap")
    parser.add_argument("--passed-only", action="store_true",
                        help="write only passed.csv; omit failed.csv and excluded_financials.csv")
    parser.add_argument("--fresh", action="store_true", help="ignore saved data from today and refetch")
    parser.add_argument("--outdir", default="screen_runs")
    args = parser.parse_args()

    if args.passed_limit is not None and args.passed_limit < 1:
        parser.error("--passed-limit must be greater than 0")

    run_date = dt.date.today().isoformat()
    out = Path(args.outdir) / run_date
    out.mkdir(parents=True, exist_ok=True)
    final_path = out / "raw_metrics.csv"
    partial_path = out / "raw_partial.csv"

    if args.fresh:
        for p in (final_path, partial_path):
            p.unlink(missing_ok=True)

    pledge_map = load_pledge(args.pledge)
    if pledge_map is None:
        print("Note: no pledge file given, so the promoter pledge rule is skipped.\n", flush=True)

    if final_path.exists():
        print(f"Using today's saved data: {final_path} (use --fresh to refetch)", flush=True)
        raw = pd.read_csv(final_path)
        errors = []
    else:
        symbols = load_universe(args.universe)
        if args.limit:
            symbols = symbols[:args.limit]
        print(f"Universe: {len(symbols)} symbols", flush=True)

        raw, errors = fetch_all(symbols, args.workers, partial_path)
        if raw.empty:
            print("No data was fetched. Check your internet connection and the fetch_errors.csv file.")
            if errors:
                pd.DataFrame(errors).to_csv(out / "fetch_errors.csv", index=False)
            return
        raw.to_csv(final_path, index=False)

    if errors:
        pd.DataFrame(errors).to_csv(out / "fetch_errors.csv", index=False)

    is_fin = (raw["industry"].fillna("").str.contains(FINANCIAL_PATTERN)
              | raw["sector"].fillna("").str.contains("Financial", case=False))
    financials = raw[is_fin]
    universe = raw[~is_fin].copy()

    universe["failed_rules"] = ["; ".join(apply_rules(r, pledge_map))
                                for _, r in universe.iterrows()]
    universe["passed"] = universe["failed_rules"] == ""

    passed = universe[universe["passed"]].sort_values("mcap_cr", ascending=False)
    failed = universe[~universe["passed"]]

    passed_output = passed.head(args.passed_limit) if args.passed_limit is not None else passed
    passed_output.to_csv(out / "passed.csv", index=False)
    if not args.passed_only:
        failed[["symbol", "name", "failed_rules"]].to_csv(out / "failed.csv", index=False)
        financials.to_csv(out / "excluded_financials.csv", index=False)

    print(f"\nFetched:                 {len(raw)}")
    print(f"Fetch errors:            {len(errors)}")
    print(f"Financials excluded:     {len(financials)}")
    print(f"Screened:                {len(universe)}")
    print(f"Passed all rules:        {len(passed)}")
    if args.passed_limit is not None:
        print(f"Passed records written:  {len(passed_output)}")
    if not passed_output.empty:
        print("\nPassed (by market cap):")
        for _, r in passed_output.iterrows():
            print(f"  {r['symbol']:<14} {str(r['name'])[:32]:<32} "
                  f"mcap ₹{r['mcap_cr']:,.0f} cr  ROE {r['roe']:.1f}%  P/E {r['pe']:.1f}")
    print(f"\nOutputs in: {out}")
    print("Reminder: yfinance data can be wrong or incomplete. Verify before acting.")


if __name__ == "__main__":
    main()