"""Audit saved binary predictions and plot paired results without training."""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.metrics import evaluate_probs, risk_coverage


def analyze(results, data):
    table = pd.read_csv(results / "raw/all_metrics.csv")
    output = results / "analysis"
    output.mkdir(exist_ok=True)
    with np.load(data) as archive:
        labels = archive["test_labels"].reshape(-1)
        images = archive["test_images"]
    expected = {(m, s, v) for m in ("ce", "focal", "bsce_gra")
                for s in (1, 2, 3) for v in ("raw", "temperature_scaled")}
    keys = ["method", "seed", "variant"]
    if set(table[keys].itertuples(index=False, name=None)) != expected or len(table) != 18:
        raise ValueError("Expected paired predictions for three methods and seeds 1–3")
    cases = []
    for (method, seed), pair in table.groupby(keys[:2]):
        fig, (rel, counts, rc) = plt.subplots(1, 3, figsize=(12, 3.6))
        rel.plot([0.5, 1], [0.5, 1], "--", color="gray")
        baseline = None
        for row in pair.sort_values("variant").itertuples():
            variant = row.variant
            pred = pd.read_csv(results / f"raw/predictions_{method}_seed{seed}_{variant}.csv")
            probs = pred[["prob_class0", "prob_class1"]].to_numpy(dtype=np.float32)
            np.testing.assert_array_equal(labels, pred.true_label)
            np.testing.assert_allclose(probs.sum(1), 1, atol=2e-7)
            np.testing.assert_array_equal(probs.argmax(1), pred.predicted_label)
            np.testing.assert_allclose(probs.max(1), pred.confidence)
            if baseline is None:
                baseline = pred.predicted_label
            np.testing.assert_array_equal(baseline, pred.predicted_label)
            metrics, bins = evaluate_probs(probs, labels, 15)
            coverage, risk, selective = risk_coverage(probs, labels)
            for key, value in (metrics | selective).items():
                if key != "confusion_matrix":
                    np.testing.assert_allclose(value, getattr(row, key), atol=1e-6,
                                               err_msg=f"{method}/{seed}/{variant}/{key}")
            valid = [b for b in bins if b["count"]]
            rel.plot([b["confidence"] for b in valid], [b["accuracy"] for b in valid],
                     "o-", label=variant)
            counts.stairs([b["count"] for b in bins], np.linspace(0, 1, 16), label=variant)
            rc.plot(coverage, risk, linestyle="-" if variant == "raw" else "--", label=variant)
            if variant == "raw":
                errors = pred[pred.predicted_label != labels].nlargest(1, "confidence")
                for idx, error in errors.iterrows():
                    cases.append((method, seed, idx, int(labels[idx]),
                                  int(error.predicted_label), error.confidence))
        rel.set(xlabel="Mean confidence", ylabel="Accuracy", ylim=(-0.02, 1.02))
        counts.set(xlabel="Confidence bin", ylabel="Sample count")
        rc.set(xlabel="Coverage", ylabel="Selective risk")
        rel.legend(fontsize=8)
        fig.suptitle(f"{method} | seed {seed}")
        fig.tight_layout()
        fig.savefig(output / f"{method}_seed{seed}.png", dpi=170)
        plt.close(fig)
    errors = pd.DataFrame(cases, columns=["method", "seed", "test_index", "true_label",
                                          "predicted_label", "confidence"])
    errors.to_csv(output / "high_confidence_errors.csv", index=False)
    fig, axes = plt.subplots(3, 3, figsize=(8, 8))
    for ax, (method, seed, idx, y, pred, conf) in zip(axes.flat, cases):
        ax.imshow(images[idx].squeeze(), cmap="gray", interpolation="nearest")
        ax.set_title(f"{method} s{seed} | #{idx}\ny={y}, pred={pred}, p={conf:.4f}", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output / "error_gallery.png", dpi=150)
    plt.close(fig)
    print(f"Verified 18 prediction files with {len(labels)} samples each. Figures: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results/main_28")
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/pneumoniamnist.npz")
    args = parser.parse_args()
    analyze(args.results, args.data)
