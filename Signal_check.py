
import os
import pandas as pd
import numpy as np
import psutil
from collections import Counter

# CHANGE THIS PATH
FILE_PATH = r"C:\Users\harsh\OneDrive\Desktop\Neowork\new_virtaldb_output\artifact_screening_neurokit_v2\automated_artifact_beat_pipeline_v1\cleaned_signal_windows.csv\cleaned_signal_windows.csv"

CHUNK_SIZE = 200_000

print("\n========== DATASET INFORMATION ==========")

print("File size:",
      round(os.path.getsize(FILE_PATH) / (1024**3), 2), "GB")

print("Available RAM:",
      round(psutil.virtual_memory().available / (1024**3), 2), "GB")

# Read a small sample
sample = pd.read_csv(FILE_PATH, nrows=10000)

print("\n========== COLUMNS ==========")
print(sample.columns.tolist())

print("\n========== DATA TYPES ==========")
print(sample.dtypes)

print("\n========== SAMPLE DATA ==========")
print(sample.head(10))

print("\n========== BASIC STATISTICS ==========")
print(sample.describe(include="all").T)

print("\n========== MISSING VALUES IN SAMPLE ==========")
print(sample.isnull().sum())

print("\n========== FULL DATASET SCAN ==========")

total_rows = 0
missing_counts = Counter()

for chunk in pd.read_csv(
    FILE_PATH,
    chunksize=CHUNK_SIZE
):
    total_rows += len(chunk)

    for col, count in chunk.isnull().sum().items():
        missing_counts[col] += int(count)

    if total_rows % 1_000_000 < CHUNK_SIZE:
        print("Rows scanned:", f"{total_rows:,}")

print("\n========== FINAL RESULTS ==========")
print("Total rows:", f"{total_rows:,}")

print("\nFull dataset missing values:")

for col, count in missing_counts.items():
    print(col, ":", f"{count:,}")

print("\nNumeric columns:")
print(sample.select_dtypes(include=np.number).columns.tolist())

print("\nCategorical columns:")
print(sample.select_dtypes(exclude=np.number).columns.tolist())
