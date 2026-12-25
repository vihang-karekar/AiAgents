#!/usr/bin/env python3
"""
Screen NSE stocks with yfinance, reproducing a Screener.in-style query.

Rules (all must pass):
    Market cap > 5000 crore
    ROE > 15%
    ROCE > 15%
    Debt-to-equity < 0.5
    Sales growth (3y CAGR, see note) > 10%
    Profit growth (3y CAGR, see note) > 10%
    Profit after tax (last year) > 0
    Promoter pledge < 5%          (only if pledge.csv is provided)
    Free cash flow (last year) > 0
    Cash from operations (last year) > 0
    P/E < 50
    Current ratio > 1

Notes:
- yfinance usually provides about four annual periods, so growth is a 3-year CAGR,
  not the 5-year figure Screener uses.
- Promoter pledge is not in yfinance. Provide pledge.csv (columns: symbol,pledged_pct)
  if you want that rule applied. Otherwise it is skipped and flagged.
- Banks, NBFCs and insurers are excluded by sector, since these ratios do not apply.
- yfinance data for Indian stocks is unofficial and sometimes missing or wrong.
  Verify any stock that passes against the company's filings.

Usage:
    python yfinance_screen.py                       # uses default NSE equity list
    python yfinance_screen.py --universe tickers.txt  # one symbol per line, e.g. RELIANCE
    python yfinance_screen.py --universe EQUITY_L.csv --limit 50   # quick test
    python yfinance_screen.py --pledge pledge.csv

Requires: pip install yfinance pandas numpy
Outputs go to screen_runs/YYYY-MM-DD/ and a raw-data cache is kept for the day.
"""

import argparse
import datetime as dt
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

CRITERIA = {
    "mcap_cr_min":     5000,
    "roe_min":         15,
    "roce_min":        15,
    "debt_equity_max": 0.5,
    "sales_g_min":     10,
    "profit_g_min":    10,
    "pat_min":         0,
    "pledge_max":      5,
    "fcf_min":         0,
    "cfo_min":         0,
    "pe_max":          50,
    "current_ratio_min": 1,
}

FINANCIAL_PATTERN = re.compile(
    r"bank|finance|financial|insurance|nbfc|asset management|capital market", re.I
)

NSE_EQUITY_LIST = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
SLEEP_SECONDS = 0.5   # be gentle with Yahoo


def row_values(stmt, *names):
    """Return the non-null values of the first matching row, newest first."""
    if stmt is None or stmt.empty:
        return []
    for name in names:
        if name in stmt.index:
            return stmt.loc[name].dropna().tolist()
    return []


def latest(values):
    return values[0] if values else np.nan


def cagr(values):
    """Compound annual growth from the oldest to the newest value. Needs positive endpoints."""
    if len(values) < 2:
        return np.nan
    new, old = values[0], values[-1]
    if new <= 0 or old <= 0:
        return np.nan
    years = len(values) - 1
    return ((new / old) ** (1 / years) - 1) * 100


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

    mcap = info.get("marketCap", np.nan)
    mcap_cr = mcap / 1e7 if pd.notna(mcap) else np.nan

    pe = info.get("trailingPE", np.nan)
    if pd.isna(pe):
        price, eps = info.get("currentPrice", np.nan), info.get("trailingEps", np.nan)
        pe = safe_div(price, eps)

    capital_employed = (latest(total_assets) - latest(current_liab)
                        if total_assets and current_liab else np.nan)

    return {
        "symbol": symbol,
        "name": info.get("shortName", symbol),
        "industry": info.get("industry", "") or "",
        "sector": info.get("sector", "") or "",
        "mcap_cr": mcap_cr,
        "pe": pe,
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


def load_universe(path):
    """Accepts an NSE EQUITY_L.csv (uses EQ series) or a plain text list of symbols."""
    if path is None:
        try:
            eq = pd.read_csv(NSE_EQUITY_LIST)
            eq.columns = [c.strip() for c in eq.columns]
            if "SERIES" in eq.columns:
                eq = eq[eq["SERIES"].str.strip() == "EQ"]
            return eq["SYMBOL"].str.strip().tolist()
        except Exception as exc:
            raise SystemExit(f"Could not download the NSE list ({exc}). "
                             f"Download EQUITY_L.csv manually and pass it with --universe.")

    p = Path(path)
    if p.suffix.lower() == ".csv":
        eq = pd.read_csv(p)
        eq.columns = [c.strip() for c in eq.columns]
        if "SERIES" in eq.columns:
            eq = eq[eq["SERIES"].str.strip() == "EQ"]
        return eq["SYMBOL"].astype(str).str.strip().tolist()
    return [line.strip() for line in p.read_text().splitlines() if line.strip()]


def load_pledge(path):
    if path is None or not Path(path).exists():
        return None
    p = pd.read_csv(path)
    p["symbol"] = p["symbol"].astype(str).str.strip()
    return dict(zip(p["symbol"], p["pledged_pct"].astype(float)))


def apply_rules(row, pledge_map):
    """Return a list of failed rules for one stock (empty list = passed)."""
    c = CRITERIA
    checks = [
        ("mcap_cr",      ">", c["mcap_cr_min"],       "market cap"),
        ("roe",          ">", c["roe_min"],           "ROE"),
        ("roce",         ">", c["roce_min"],          "ROCE"),
        ("debt_equity",  "<", c["debt_equity_max"],   "debt/equity"),
        ("sales_g",      ">", c["sales_g_min"],       "sales growth"),
        ("profit_g",     ">", c["profit_g_min"],      "profit growth"),
        ("pat_last",     ">", c["pat_min"],           "PAT"),
        ("fcf_last",     ">", c["fcf_min"],           "FCF"),
        ("cfo_last",     ">", c["cfo_min"],           "CFO"),
        ("pe",           "<", c["pe_max"],            "P/E"),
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
        elif pledge >= CRITERIA["pledge_max"]:
            fails.append(f"pledge {pledge:.2f}% (need < {CRITERIA['pledge_max']})")
    return fails


def main():
    parser = argparse.ArgumentParser(description="yfinance screen for NSE stocks.")
    parser.add_argument("--universe", help="EQUITY_L.csv or a text file of symbols (default: download NSE list)")
    parser.add_argument("--pledge", help="optional CSV with columns symbol,pledged_pct")
    parser.add_argument("--limit", type=int, help="only process the first N symbols (for testing)")
    parser.add_argument("--outdir", default="screen_runs")
    args = parser.parse_args()

    run_date = dt.date.today().isoformat()
    out = Path(args.outdir) / run_date
    out.mkdir(parents=True, exist_ok=True)
    cache_path = out / "raw_metrics.csv"

    pledge_map = load_pledge(args.pledge)
    if pledge_map is None:
        print("Note: no pledge file given, so the promoter pledge rule is skipped.\n")

    if cache_path.exists():
        print(f"Using today's cached data: {cache_path}")
        raw = pd.read_csv(cache_path)
    else:
        symbols = load_universe(args.universe)
        if args.limit:
            symbols = symbols[:args.limit]
        print(f"Fetching {len(symbols)} symbols from Yahoo Finance (this takes a while)...")

        rows, errors = [], []
        for i, sym in enumerate(symbols, 1):
            try:
                rows.append(fetch_metrics(sym))
            except Exception as exc:
                errors.append({"symbol": sym, "error": str(exc)[:120]})
            if i % 25 == 0:
                print(f"  {i}/{len(symbols)}")
            time.sleep(SLEEP_SECONDS)

        raw = pd.DataFrame(rows)
        raw.to_csv(cache_path, index=False)
        if errors:
            pd.DataFrame(errors).to_csv(out / "fetch_errors.csv", index=False)

    is_fin = (raw["industry"].fillna("").str.contains(FINANCIAL_PATTERN)
              | raw["sector"].fillna("").str.contains("Financial", case=False))
    financials = raw[is_fin]
    universe = raw[~is_fin].copy()

    universe["failed_rules"] = universe.apply(lambda r: "; ".join(apply_rules(r, pledge_map)), axis=1)
    universe["passed"] = universe["failed_rules"] == ""

    passed = universe[universe["passed"]].sort_values("mcap_cr", ascending=False)
    failed = universe[~universe["passed"]]

    passed.to_csv(out / "passed.csv", index=False)
    failed[["symbol", "name", "failed_rules"]].to_csv(out / "failed.csv", index=False)
    financials.to_csv(out / "excluded_financials.csv", index=False)

    print(f"\nFetched:                 {len(raw)}")
    print(f"Financials excluded:     {len(financials)}")
    print(f"Screened:                {len(universe)}")
    print(f"Passed all rules:        {len(passed)}")
    if not passed.empty:
        print("\nPassed (by market cap):")
        for _, r in passed.iterrows():
            print(f"  {r['symbol']:<14} {str(r['name'])[:32]:<32} "
                  f"mcap ₹{r['mcap_cr']:,.0f} cr  ROE {r['roe']:.1f}%  P/E {r['pe']:.1f}")
    print(f"\nOutputs in: {out}")
    print("Reminder: yfinance data can be wrong or incomplete. Verify before acting.")


if __name__ == "__main__":
    main()