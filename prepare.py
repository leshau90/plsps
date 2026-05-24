#!/usr/bin/env python3
"""
prepare.py — Clean and split raw survey CSV for PLS-SEM analysis.

For each CSV found in unprepared/ (or a file you specify):

  1. Detects indicator columns via the trailing code in their header, e.g.
       "Pimpinan mampu ... (X1.1.1)"  →  code X1.1.1  →  column name X111
  2. Non-indicator columns (demographics, timestamp, etc.) are kept as-is.
  3. If two or more columns produce the same cleaned variable name, the
     LAST (rightmost) occurrence is kept and earlier ones are dropped.
  4. Likert text in indicator cells is converted to integers 1–5:
       Sangat Setuju      → 5   (most positive)
       Setuju             → 4
       Netral / Ragu-ragu → 3
       Tidak Setuju       → 2
       Sangat Tidak Setuju→ 1   (most negative)
     Unrecognised values are left as NaN with a warning.

Outputs (using the same filename as the source):
  input/<file>.csv      — indicator columns only, numeric 1-5, renamed headers
  meta-input/<file>.csv — non-indicator columns only, original values

Usage:
  python prepare.py                          # process all CSVs in unprepared/
  python prepare.py unprepared/hasil-polda.csv
  python prepare.py --src unprepared --input-dir input --meta-dir meta-input
"""

import os, sys, re, argparse
import pandas as pd
import numpy as np

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))

# ── Likert mapping (case-insensitive, strips whitespace) ──────────────────────
LIKERT = {
    'sangat setuju':       5,
    'sangat setuju ':      5,
    'setuju':              4,
    'netral':              3,
    'ragu-ragu':           3,
    'ragu ragu':           3,
    'kurang setuju':       2,
    'tidak setuju':        2,
    'sangat tidak setuju': 1,
    'sangat kurang setuju':1,
}

# Pattern: column ends with (X1.1.1) or (Y2.3.1) — letter + digits + dotted numbers
INDICATOR_RE = re.compile(r'\(([A-Za-z]\d+(?:\.\d+)+)\)\s*$')


# ── Helpers ───────────────────────────────────────────────────────────────────

def extract_code(header: str):
    """
    Return (clean_var_name, is_indicator).
    clean_var_name for indicators: 'X1.1.1' → 'X111' (dots removed).
    Returns (None, False) if not an indicator column.
    """
    m = INDICATOR_RE.search(header)
    if not m:
        return None, False
    code = m.group(1)           # e.g. 'X1.1.1'
    name = code.replace('.', '') # e.g. 'X111'
    return name, True


def convert_likert(series: pd.Series, col_name: str):
    """Convert a column of Likert text to integer 1-5."""
    def _map(val):
        if pd.isna(val) or str(val).strip() == '':
            return np.nan
        key = str(val).strip().lower()
        if key in LIKERT:
            return LIKERT[key]
        return np.nan   # unrecognised — reported below

    converted = series.map(_map)
    unknown = series[converted.isna() & series.notna() & (series.str.strip() != '')]
    if not unknown.empty:
        unique_bad = unknown.unique()
        print(f'  WARNING [{col_name}]: unrecognised Likert values → '
              f'{list(unique_bad)}  ({len(unknown)} cells set to NaN)')
    return converted.astype('Int64')   # nullable integer


# ── Core processing ───────────────────────────────────────────────────────────

def process_file(src_path: str, input_dir: str, meta_dir: str):
    filename = os.path.basename(src_path)
    print(f'\nProcessing: {src_path}')

    df = pd.read_csv(src_path, dtype=str)
    print(f'  Rows: {len(df)}   Columns: {len(df.columns)}')

    # ── Classify columns ──────────────────────────────────────────────────────
    meta_cols = []
    ind_cols  = {}   # var_name -> list of original column names (in order)

    for col in df.columns:
        var_name, is_ind = extract_code(col)
        if is_ind:
            ind_cols.setdefault(var_name, []).append(col)
        else:
            meta_cols.append(col)

    print(f'  Meta columns  : {len(meta_cols)}')
    print(f'  Indicator cols: {sum(len(v) for v in ind_cols.values())} raw  '
          f'→ {len(ind_cols)} unique variable names')

    # ── Resolve duplicates: keep LAST occurrence of each var name ─────────────
    duplicates = {k: v for k, v in ind_cols.items() if len(v) > 1}
    if duplicates:
        print(f'  Duplicates resolved (keeping last):')
        for var, cols in duplicates.items():
            dropped = cols[:-1]
            print(f'    {var}: dropped {dropped}, kept "{cols[-1]}"')

    # Final indicator mapping: var_name -> single original column (the last one)
    ind_final = {var: cols[-1] for var, cols in ind_cols.items()}

    # Preserve original column order for variable names
    seen_vars = []
    seen_set  = set()
    for col in df.columns:
        var_name, is_ind = extract_code(col)
        if is_ind and var_name not in seen_set:
            seen_vars.append(var_name)
            seen_set.add(var_name)

    # ── Build indicator DataFrame ─────────────────────────────────────────────
    ind_df = pd.DataFrame(index=df.index)
    unknown_total = 0
    for var in seen_vars:
        orig_col = ind_final[var]
        converted = convert_likert(df[orig_col], var)
        ind_df[var] = converted
        unknown_total += converted.isna().sum()

    print(f'  Likert conversion: {ind_df.size - unknown_total}/{ind_df.size} cells mapped'
          + (f', {unknown_total} NaN' if unknown_total else ''))

    # ── Build meta DataFrame ──────────────────────────────────────────────────
    meta_df = df[meta_cols].copy()

    # ── Save outputs ──────────────────────────────────────────────────────────
    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(meta_dir,  exist_ok=True)

    ind_path  = os.path.join(input_dir, filename)
    meta_path = os.path.join(meta_dir,  filename)

    ind_df.to_csv(ind_path,  index=False)
    meta_df.to_csv(meta_path, index=False)

    print(f'  Written: {ind_path}  '
          f'({len(ind_df)} rows × {len(ind_df.columns)} cols)')
    print(f'  Written: {meta_path}  '
          f'({len(meta_df)} rows × {len(meta_df.columns)} cols)')

    # ── Print variable summary ────────────────────────────────────────────────
    lvs = {}
    for var in seen_vars:
        lv = re.match(r'([A-Za-z]\d)', var).group(1)
        lvs.setdefault(lv, []).append(var)
    print(f'  Latent variables detected:')
    for lv, items in lvs.items():
        print(f'    {lv}: {len(items)} items  ({items[0]} … {items[-1]})')

    return ind_df, meta_df


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description='Prepare raw survey CSV → input/ (numeric indicators) + meta-input/ (demographics)'
    )
    ap.add_argument('files', nargs='*',
                    help='CSV file(s) to process. Defaults to all CSVs in --src.')
    ap.add_argument('--src',       default=os.path.join(SCRIPT_DIR, 'unprepared'),
                    metavar='DIR', help='Source folder (default: unprepared/)')
    ap.add_argument('--input-dir', default=os.path.join(SCRIPT_DIR, 'input'),
                    metavar='DIR', help='Output for indicator CSVs (default: input/)')
    ap.add_argument('--meta-dir',  default=os.path.join(SCRIPT_DIR, 'meta-input'),
                    metavar='DIR', help='Output for meta CSVs (default: meta-input/)')
    args = ap.parse_args()

    if args.files:
        paths = args.files
    else:
        if not os.path.isdir(args.src):
            print(f'ERROR: source folder not found: {args.src}')
            sys.exit(1)
        paths = sorted(
            os.path.join(args.src, f)
            for f in os.listdir(args.src)
            if f.lower().endswith('.csv')
        )
        if not paths:
            print(f'No CSV files found in {args.src}/')
            sys.exit(0)

    print(f'Files to process: {len(paths)}')
    for path in paths:
        process_file(path, args.input_dir, args.meta_dir)

    print('\nDone.')


if __name__ == '__main__':
    main()
