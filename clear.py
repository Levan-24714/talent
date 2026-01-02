#!/usr/bin/env python3
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).parent     
INPUT_CSV = ROOT / "test.csv"     
OUTPUT_CSV = ROOT / "test_result.csv"
DROP_COL = "category_name"

def main():
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_CSV.resolve()}")

    df = pd.read_csv(INPUT_CSV, encoding="utf-8-sig")

    if DROP_COL not in df.columns:
        print(f"[WARN] Column '{DROP_COL}' not found. Available columns: {list(df.columns)}")
    else:
        df = df.drop(columns=[DROP_COL])
        print(f"[OK] Dropped column: {DROP_COL}")

    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    print(f"[OK] Saved: {OUTPUT_CSV.resolve()} | shape={df.shape}")

if __name__ == "__main__":
    main()
