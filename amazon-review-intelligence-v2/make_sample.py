"""
Run this once to create a sample CSV for the live demo.
The full dataset is too large for GitHub (700K rows).
This creates a representative 5,000-row sample.

Usage:
    python make_sample.py --input data/Amazon_reviews_2023.csv
"""

import pandas as pd
import argparse
import os

parser = argparse.ArgumentParser()
parser.add_argument("--input",  default="data/Amazon_reviews_2023.csv")
parser.add_argument("--output", default="data/sample_reviews.csv")
parser.add_argument("--n",      type=int, default=5000)
args = parser.parse_args()

print(f"Loading {args.input}...")
df = pd.read_csv(args.input)
print(f"  Full dataset: {len(df):,} rows")

# Stratified sample: keep rating distribution representative
sample = df.groupby("rating", group_keys=False).apply(
    lambda x: x.sample(min(len(x), int(args.n * len(x) / len(df))), random_state=42)
)
sample = sample.sample(frac=1, random_state=42).reset_index(drop=True)

os.makedirs(os.path.dirname(args.output), exist_ok=True)
sample.to_csv(args.output, index=False)
print(f"  Sample saved: {args.output}  ({len(sample):,} rows)")
print("  Rating distribution preserved:")
print(sample["rating"].value_counts().sort_index().to_string())
