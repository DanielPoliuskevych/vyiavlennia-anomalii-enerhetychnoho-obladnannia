"""Rescale SKAB sensor values to the anomaly-free baseline medians."""

import pandas as pd
import numpy as np
from pathlib import Path


BASELINE_FILE = "anomaly-free.csv"
FILES_TO_SCALE = [
    "1.csv",
]
OUTPUT_DIR = "."

SENSOR_COLS = [
    "Accelerometer1RMS",
    "Accelerometer2RMS",
    "Current",
    "Pressure",
    "Temperature",
    "Thermocouple",
    "Voltage",
    "Volume Flow RateRMS",
]
NON_SCALE_COLS = ["datetime", "anomaly", "changepoint"]


def read_skab(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";")
    df.columns = [c.strip() for c in df.columns]
    return df


def compute_baseline_medians(df: pd.DataFrame) -> dict:
    medians = {}
    for col in SENSOR_COLS:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").dropna()
            medians[col] = float(np.median(vals)) if len(vals) > 0 else None
    return medians


def scale_file(input_path: str, baseline_medians: dict, output_dir: str):
    df = read_skab(input_path)
    fname = Path(input_path).name
    out_path = str(Path(output_dir) / f"scaled_{fname}")

    ratios = {}
    print(f"\n  File: {fname}")
    print(f"  {'Sensor':<25} {'File median':>12} {'Baseline median':>16} {'Ratio':>8}")
    print("  " + "-" * 65)

    for col in SENSOR_COLS:
        if col not in df.columns:
            continue

        vals = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(vals) == 0:
            continue

        # The median is computed over the entire input file.
        file_median = float(np.median(vals))
        base_median = baseline_medians.get(col)

        if base_median is None or base_median == 0 or file_median == 0:
            ratio = 1.0
        else:
            ratio = base_median / file_median

        ratios[col] = ratio
        flag = " ← scaled" if abs(ratio - 1.0) > 0.05 else ""
        print(f"  {col:<25} {file_median:>12.5f} {base_median:>16.5f} {ratio:>8.3f}{flag}")

        df[col] = pd.to_numeric(df[col], errors="coerce") * ratio

    df.to_csv(out_path, sep=";", index=False)
    print(f"\n  → Saved: {out_path}")
    return ratios


def main():
    print("=" * 70)
    print("SKAB Signal Rescaler — aligning files to anomaly-free baseline")
    print("=" * 70)

    print(f"\nLoading baseline: {BASELINE_FILE}")
    baseline_df = read_skab(BASELINE_FILE)
    baseline_medians = compute_baseline_medians(baseline_df)

    print("\nBaseline medians:")
    for col, val in baseline_medians.items():
        if val is not None:
            print(f"  {col:<25}: {val:.5f}")

    all_ratios = {}
    for fpath in FILES_TO_SCALE:
        if not Path(fpath).exists():
            print(f"\n  WARNING: {fpath} not found — skipping")
            continue

        ratios = scale_file(fpath, baseline_medians, OUTPUT_DIR)
        all_ratios[fpath] = ratios

    print("\n" + "=" * 70)
    print("Done. Upload scaled_*.csv files via POST /ingest")
    print("The anomaly labels are preserved — ground truth unchanged.")
    print("=" * 70)


if __name__ == "__main__":
    main()