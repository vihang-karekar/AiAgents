#!/usr/bin/env python3
"""
Screen Indian listed stocks (NSE/BSE) for long-term, moderate-risk investing.

Input : a CSV exported from Screener.in (a screen or query result you saved).
Output (per run, in screen_runs/YYYY-MM-DD/):
    ranked.csv              stocks that passed every rule, ranked by score
    rejected.csv            stocks that failed, with the rules they failed
    excluded_financials.csv banks/NBFCs/insurers, which need different rules
    research_prompts/*.md   one research brief per top-ranked stock
    run_log.csv (top level) one line per run, so you can review past decisions

This is a research aid, not investment advice. Verify every number against
the company's filings before acting on it.

Usage:
    python screen_indian_stocks.py my_screener_export.csv
    python screen_indian_stocks.py my_screener_export.csv --show-columns
    python screen_indian_stocks.py my_screener_export.csv --top 20

Requires: Python 3.9+, pandas, numpy   (pip install pandas numpy)
"""

import argparse
import datetime as dt
import operator
import re
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1. Column mapping: internal name -> Screener export header.
#    Screener's headers can change. Run with --show-columns to see the exact
#    headers in your file, then edit the right-hand side if needed.
#    Columns that are missing from your file are skipped with a warning.
# ---------------------------------------------------------------------------
COLUMN_MAP = {
    "name":         "Name",
    "symbol":       "Symbol",
    "sector":       "Industry",
    "mcap_cr":      "Market Capitalization",   # ₹ crore
    "price":        "Current Price",
    "pe":           "Price to Earning",
    "roe":          "ROE",                     # %
    "roce":         "ROCE",                    # %
    "opm":          "OPM",                     # operating profit margin, %
    "debt_equity":  "Debt to equity",
    "sales_g5":     "Sales growth 5Years",     # %
    "profit_g5":    "Profit growth 5Years",    # %
    "pledge":       "Pledged percentage",      # %
    "promoter_chg": "Change in promoter holding 3Years",  # optional, %
    "fcf_last":     "Free cash flow last year",           # optional, ₹ crore
}

# ---------------------------------------------------------------------------
# 2. Hard filters for long-term, moderate-risk investing.
#    A stock must pass every rule. Tune these to your own view.
# ---------------------------------------------------------------------------
CRITERIA = {
    "mcap_cr_min":     2000,   # ₹ crore; avoids thinly traded small caps
    "roe_min":         15,     # % ; quality of the business
    "roce_min":        15,     # % ; quality of capital employed
    "opm_min":         15,     # % ; pricing power and margin cushion
    "debt_equity_max": 0.5,    # non-financials only
    "sales_g5_min":    10,     # % per year over 5 years
    "profit_g5_min":   10,     # % per year over 5 years
    "pledge_max":      5,      # % of promoter holding pledged
    "pe_max":          60,     # sanity cap on valuation
    "fcf_positive":    True,   # free cash flow positive last year (if column present)
}

# 3. Ranking weights for stocks that pass. Must sum to 1.0.
WEIGHTS = {
    "quality":   0.35,
    "growth":    0.25,
    "valuation": 0.20,
    "balance":   0.10,
    "ownership": 0.10,
}

# Banks, NBFCs and insurers do not fit debt/equity or margin rules. Kept separate.
FINANCIAL_PATTERN = re.compile(
    r"bank|finance|financial|insurance|nbfc|asset management|capital market", re.I
)

OPS = {">=": operator.ge, "<=": operator.le, ">": operator.gt}
TEXT_FIELDS = {"name", "symbol", "sector"}
TOP_COLUMNS = [
    "name", "symbol", "score", "s_quality", "s_growth", "s_valuation",
    "s_balance", "s_ownership", "mcap_cr", "price", "pe", "peg", "roe",
    "roce", "opm", "sales_g5", "profit_g5", "debt_equity", "pledge",
]


def to_number(value):
    """Turn Screener-style strings like '1,234', '12.5%', '₹ 3,400 Cr.' into floats."""
    if pd.isna(value):
        return np.nan
    cleaned = re.sub(r"[,%₹\s]|Cr\.?", "", str(value))
    try:
        return float(cleaned)
    except ValueError:
        return np.nan


def load(path, show_columns=False):
    """Read the export and return (dataframe with internal names, set of fields found)."""
    raw = pd.read_csv(path, dtype=str)
    raw.columns = [c.strip() for c in raw.columns]

    if show_columns:
        print("Columns in your file:")
        for col in raw.columns:
            print("  ", col)
        print()

    df = pd.DataFrame(index=raw.index)
    available = set()
    for key, header in COLUMN_MAP.items():
        if header not in raw.columns:
            df[key] = np.nan
            continue
        available.add(key)
        if key in TEXT_FIELDS:
            df[key] = raw[header].fillna("")
        else:
            df[key] = raw[header].map(to_number)

    missing = [h for k, h in COLUMN_MAP.items() if k not in available]
    if missing:
        print("Warning: these columns were not found and their rules will be skipped:")
        for h in missing:
            print("   -", h)
        print()

    return df, available


def apply_rules(df, available):
    """Return df with 'failed_rules' (text) and 'passed' (bool) for each stock."""
    c = CRITERIA
    checks = [
        ("mcap_cr",     ">=", c["mcap_cr_min"]),
        ("roe",         ">=", c["roe_min"]),
        ("roce",        ">=", c["roce_min"]),
        ("opm",         ">=", c["opm_min"]),
        ("debt_equity", "<=", c["debt_equity_max"]),
        ("sales_g5",    ">=", c["sales_g5_min"]),
        ("profit_g5",   ">=", c["profit_g5_min"]),
        ("pledge",      "<=", c["pledge_max"]),
        ("pe",          "<=", c["pe_max"]),
    ]
    if c["fcf_positive"]:
        checks.append(("fcf_last", ">", 0))

    reasons = []
    for _, row in df.iterrows():
        fails = []
        for field, op, threshold in checks:
            if field not in available:
                continue
            value = row[field]
            if pd.isna(value):
                fails.append(f"missing {field}")
            elif not OPS[op](value, threshold):
                fails.append(f"{field}={value:g} (need {op} {threshold:g})")
        reasons.append("; ".join(fails))

    out = df.copy()
    out["failed_rules"] = reasons
    out["passed"] = out["failed_rules"] == ""
    return out


def percentile(series, higher_is_better=True):
    """Percentile rank (0-100) within the shortlist. Missing values get a neutral 50."""
    s = series if higher_is_better else -series
    return s.rank(pct=True).mul(100).fillna(50)


def score(df, available):
    """Score the stocks that passed. Returns them sorted best first."""
    d = df[df["passed"]].copy()
    if d.empty:
        return d

    d["peg"] = d["pe"] / d["profit_g5"].where(d["profit_g5"] > 0)

    parts = {
        "quality": pd.concat([
            percentile(d["roe"]), percentile(d["roce"]), percentile(d["opm"]),
        ], axis=1).mean(axis=1),
        "growth": pd.concat([
            percentile(d["sales_g5"]), percentile(d["profit_g5"]),
        ], axis=1).mean(axis=1),
        "valuation": percentile(d["peg"], higher_is_better=False),
        "balance":   percentile(d["debt_equity"], higher_is_better=False),
    }

    ownership = [percentile(d["pledge"], higher_is_better=False)]
    if "promoter_chg" in available:
        ownership.append(percentile(d["promoter_chg"]))
    parts["ownership"] = pd.concat(ownership, axis=1).mean(axis=1)

    for key, values in parts.items():
        d[f"s_{key}"] = values.round(1)

    d["score"] = sum(WEIGHTS[k] * parts[k] for k in WEIGHTS).round(1)
    d["peg"] = d["peg"].round(2)
    return d.sort_values("score", ascending=False)


def research_prompt(row, run_date):
    """A fixed research brief so every shortlisted stock gets the same questions."""
    return f"""# Research brief: {row['name']} ({row['symbol']})

Date of screen: {run_date}
Investor profile: long-term (5+ years), moderate risk tolerance, Indian listed equity.

## Screen snapshot (from Screener export; verify before relying on it)
- Market cap: ₹{row['mcap_cr']:,.0f} crore
- ROE {row['roe']}%, ROCE {row['roce']}%, operating margin {row['opm']}%
- Sales growth (5y) {row['sales_g5']}%, profit growth (5y) {row['profit_g5']}%
- Debt/equity {row['debt_equity']}, promoter pledge {row['pledge']}%
- P/E {row['pe']}, PEG {row['peg']}
- Composite score: {row['score']} / 100

## Tasks
1. Summarise the last four quarters: revenue, EBITDA margin, and net profit. Cite the document and page for each figure.
2. Identify the main growth drivers and say whether each is structural or cyclical.
3. Give the bull case and the bear case, three points each.
4. List the top three risks, covering governance, customer or product concentration, and regulation.
5. Say what management changed in tone or guidance on the latest earnings call compared with the previous one.
6. List the specific questions I should check in the annual report or filings.

## Rules for the response
- Do not give a buy, sell, or hold recommendation.
- Mark any figure you cannot verify from a source as UNVERIFIED.
- If you lack data for a point, say so rather than estimating.
"""


def main():
    parser = argparse.ArgumentParser(description="Screen Indian stocks from a Screener.in CSV.")
    parser.add_argument("csv", help="path to the Screener.in export")
    parser.add_argument("--outdir", default="screen_runs", help="folder for outputs")
    parser.add_argument("--top", type=int, default=15, help="how many research briefs to write")
    parser.add_argument("--show-columns", action="store_true", help="print the headers in your file")
    args = parser.parse_args()

    run_date = dt.date.today().isoformat()
    out = Path(args.outdir) / run_date
    (out / "research_prompts").mkdir(parents=True, exist_ok=True)

    df, available = load(args.csv, args.show_columns)

    is_financial = df["sector"].str.contains(FINANCIAL_PATTERN)
    excluded = df[is_financial]
    universe = df[~is_financial]

    screened = apply_rules(universe, available)
    ranked = score(screened, available)

    rejected = screened[~screened["passed"]]
    excluded.to_csv(out / "excluded_financials.csv", index=False)
    rejected[["name", "symbol", "failed_rules"]].to_csv(out / "rejected.csv", index=False)

    print(f"Universe:                {len(df)}")
    print(f"Financials excluded:     {len(excluded)}")
    print(f"Screened:                {len(universe)}")
    print(f"Passed all rules:        {len(ranked)}")

    if ranked.empty:
        print("\nNo stocks passed. Check rejected.csv to see which rules are most often failed.")
    else:
        ranked.to_csv(out / "ranked.csv", columns=[c for c in TOP_COLUMNS if c in ranked.columns],
                      index=False)
        top = ranked.head(args.top)
        for _, row in top.iterrows():
            filename = f"{row['symbol'] or row['name']}".replace("/", "_").replace(" ", "_")
            (out / "research_prompts" / f"{filename}.md").write_text(
                research_prompt(row, run_date), encoding="utf-8")

        print("\nTop ranked:")
        for i, (_, row) in enumerate(top.iterrows(), 1):
            print(f"  {i:>2}. {row['name']:<30} score {row['score']}")

    log_path = Path(args.outdir) / "run_log.csv"
    log_line = pd.DataFrame([{
        "date": run_date,
        "source_file": Path(args.csv).name,
        "universe": len(df),
        "financials_excluded": len(excluded),
        "passed": len(ranked),
        "top_symbols": " ".join(ranked["symbol"].head(10).astype(str)) if not ranked.empty else "",
    }])
    log_line.to_csv(log_path, mode="a", header=not log_path.exists(), index=False)

    print(f"\nOutputs written to: {out}")
    print(f"Run logged in:      {log_path}")
    print("\nReminder: this is a research aid, not advice. Verify figures in the filings.")


if __name__ == "__main__":
    main()