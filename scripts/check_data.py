"""Inspect a PneumoniaMNIST NPZ file and print label counts."""

import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/pneumoniamnist.npz")
    args = parser.parse_args()

    if not args.data.is_file():
        parser.exit(1, f"找不到数据文件 {args.data}。请参照 README 下载数据。\n")

    with np.load(args.data) as data:
        print("NPZ keys:", data.files)
        for key in data.files:
            array = data[key]
            print(
                f"{key:15s} shape={array.shape}, dtype={array.dtype}, "
                f"min={array.min()}, max={array.max()}"
            )
            if "labels" in key:
                labels, counts = np.unique(array, return_counts=True)
                print("  label counts:", dict(zip(labels.tolist(), counts.tolist())))


if __name__ == "__main__":
    main()
