"""Train on whole videos and compare validation predictions with a fixed baseline."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from .preprocessing import CLASSES, dataset, split_sources


def evaluate(labels, predicted):
    order = list(range(len(CLASSES)))
    return {
        "class_order": list(CLASSES),
        "accuracy": accuracy_score(labels, predicted),
        "always_straight_accuracy": accuracy_score(labels, np.ones_like(labels)),
        "per_class": classification_report(labels, predicted, labels=order,
                                            target_names=CLASSES, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(labels, predicted, labels=order).tolist(),
    }


def plot_results(history, report, destination):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for ax, key in zip(axes, ("accuracy", "loss")):
        for prefix, label in [("", "Training"), ("val_", "Validation")]:
            values = history[prefix + key]
            ax.plot(range(1, len(values) + 1), values, marker=".", label=label)
        ax.set(title=key.title(), xlabel="Epoch")
        ax.legend()
    matrix = np.asarray(report["confusion_matrix"])
    ax = axes[2]
    ax.imshow(matrix, cmap="Blues", vmin=0)
    ax.set(xticks=range(3), yticks=range(3), xticklabels=CLASSES, yticklabels=CLASSES,
           xlabel="Predicted", ylabel="Geometry label", title="Validation counts")
    for (row, col), count in np.ndenumerate(matrix):
        ax.text(col, row, str(count), ha="center", va="center",
                color="white" if count > matrix.max() / 2 else "black")
    fig.savefig(destination, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", nargs="+", required=True)
    parser.add_argument("--validation", nargs="+", required=True)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1:
        parser.error("Epochs and batch size must be positive")
    train, validation = split_sources(args.train, args.validation)
    x, y = dataset(train)
    vx, vy = dataset(validation)

    import keras
    from .model import get_model

    keras.utils.set_random_seed(2211)
    model = get_model()
    history = model.fit(x, y, validation_data=(vx, vy), epochs=args.epochs,
                        batch_size=args.batch_size).history
    predicted = model.predict(vx, batch_size=args.batch_size, verbose=0).argmax(axis=1)
    report = evaluate(vy, predicted)
    report["training_counts"] = np.bincount(y, minlength=len(CLASSES)).tolist()
    report["validation_windows"] = len(vy)
    args.out.mkdir(parents=True, exist_ok=True)
    model.save(args.out / "model.keras")
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.out / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    plot_results(history, report, args.out / "evaluation.png")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
