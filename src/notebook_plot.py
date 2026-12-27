"""Plot the archived training log without executing any notebook code."""

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read_history():
    notebook = json.loads((ROOT / "COMP2211_PA2_Mini_AutoPilot.ipynb").read_text())
    lines = [
        line for cell in notebook["cells"] for output in cell.get("outputs", [])
        for line in output.get("text", []) if "val_accuracy:" in line
    ]
    pattern = r"accuracy: ([\d.e+-]+) - loss: ([\d.e+-]+) - val_accuracy: ([\d.e+-]+) - val_loss: ([\d.e+-]+)"
    values = [re.search(pattern, line) for line in lines]
    if len(values) != 25 or not all(values):
        raise ValueError("Expected 25 logged epochs in the original notebook")
    return np.array([match.groups() for match in values], dtype=float)


def main():
    history = read_history()
    epochs = np.arange(1, len(history) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.35))
    fig.subplots_adjust(top=.80, bottom=.18, left=.065, right=.975, wspace=.21)
    for index, ax in enumerate(axes):
        for offset, label, color in [(0, "Training", "#137870"), (2, "Validation", "#c04e2d")]:
            ax.plot(epochs, history[:, index + offset], color=color, label=label,
                    linewidth=2, marker=".", markersize=6)
        ax.spines[:].set_visible(False)
        ax.set_xticks([1, 5, 10, 15, 20, 25])
        ax.set_xlim(0.5, 25.5)
        ax.set_xlabel("Epoch", color="#34465b")
        ax.grid(axis="y", alpha=.25)
        ax.tick_params(length=0, pad=6, colors="#34465b")
        ax.set_title(["Accuracy", "Cross-entropy loss  ·  log scale"][index],
                     loc="left", pad=13, fontweight="bold", color="#172d43")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set_ylim(0, 1)
    axes[1].set_yscale("log")
    axes[1].legend(loc="upper right", frameon=False)
    fig.savefig(ROOT / "assets" / "notebook-training.png", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    main()
