"""
Figures of the BERT fine-tuning (Section 4.3 of the assignment).

Reads the training histories saved by the fine-tuning notebook
(trainer.state.log_history, one JSON per run) and writes:
    figures/finetune_curves.png         learning curves of the two final models
    figures/finetune_hparam_search.png  validation macro-F1 of the level-2 runs

Usage:
    python src/plot_finetune_curves.py --logs-dir results/finetune/logs
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# --- style (same as eda.py) -------------------------------------------------
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "axes.edgecolor": GRID,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "font.size": 10, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
})

# The two models selected on validation (one per level) and the level-2 search.
FINAL = [("bert_l2_lr5e-05_ep6", "Level 2 (39 classes), lr 5e-5"),
         ("bert_l1_lr5e-05_ep6", "Level 1 (6 classes), lr 5e-5")]
SEARCH = [("bert_l2_lr2e-05", "lr 2e-5, 4 epochs", BLUE),
          ("bert_l2_lr5e-05", "lr 5e-5, 4 epochs", ORANGE),
          ("bert_l2_lr5e-05_ep6", "lr 5e-5, 6 epochs", GREEN)]


def load(logs_dir, run):
    """Splits a log_history into training-loss rows and per-epoch validation rows."""
    log = json.load(open(logs_dir / f"{run}.json"))
    train = pd.DataFrame([r for r in log if "loss" in r and "eval_loss" not in r])
    val = pd.DataFrame([r for r in log if "eval_macro_f1" in r])
    return train, val


def curves(logs_dir, out):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6))
    for row, (run, title) in enumerate(FINAL):
        train, val = load(logs_dir, run)
        best = val.loc[val["eval_macro_f1"].idxmax()]

        # Loss: training (every 100 steps) and validation (every epoch)
        ax = axes[row, 0]
        ax.plot(train["epoch"], train["loss"], color=BLUE, lw=1.2, alpha=0.8)
        ax.plot(val["epoch"], val["eval_loss"], color=ORANGE, lw=2, marker="o", ms=5)
        ax.text(train["epoch"].iloc[-1], train["loss"].iloc[-1], "  train",
                color=INK2, va="center", fontsize=9)
        ax.text(val["epoch"].iloc[-1], val["eval_loss"].iloc[-1], "  validation",
                color=INK2, va="center", fontsize=9)
        ax.set_title(f"{title}: cross-entropy loss")
        ax.set_xlabel("Epoch")
        ax.set_xlim(0, val["epoch"].max() + 1.1)
        ax.set_ylim(bottom=0)

        # Validation metrics per epoch, best epoch marked
        ax = axes[row, 1]
        ax.plot(val["epoch"], val["eval_accuracy"], color=BLUE, lw=2, marker="o", ms=5)
        ax.plot(val["epoch"], val["eval_macro_f1"], color=ORANGE, lw=2, marker="o", ms=5)
        # End labels, pushed apart when the two lines end close together
        y_acc, y_f1 = val["eval_accuracy"].iloc[-1], val["eval_macro_f1"].iloc[-1]
        gap = max(0.0, 0.06 - (y_acc - y_f1)) / 2
        ax.text(val["epoch"].iloc[-1], y_acc + gap, "  accuracy",
                color=INK2, va="center", fontsize=9)
        ax.text(val["epoch"].iloc[-1], y_f1 - gap, "  macro-F1",
                color=INK2, va="center", fontsize=9)
        ax.axvline(best["epoch"], color=INK2, ls="--", lw=1)
        ax.text(best["epoch"], 0.03, f" selected: epoch {int(best['epoch'])}\n"
                f" macro-F1 {best['eval_macro_f1']:.3f}", color=INK2, fontsize=9)
        ax.set_title(f"{title}: validation metrics")
        ax.set_xlabel("Epoch")
        ax.set_xlim(0.7, val["epoch"].max() + 1.3)
        ax.set_ylim(0, 1)

    fig.tight_layout()
    fig.savefig(out / "finetune_curves.png", dpi=150)
    plt.close(fig)


def search(logs_dir, out):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for run, label, color in SEARCH:
        _, val = load(logs_dir, run)
        ax.plot(val["epoch"], val["eval_macro_f1"], color=color, lw=2, marker="o", ms=6,
                label=label)
        best = val.loc[val["eval_macro_f1"].idxmax()]
        ax.annotate(f"{best['eval_macro_f1']:.3f}", (best["epoch"], best["eval_macro_f1"]),
                    textcoords="offset points", xytext=(8, -4), color=INK2, fontsize=9)
    ax.set_title("Level 2: validation macro-F1 per epoch for each fine-tuning run")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation macro-F1")
    ax.set_xlim(0.7, 6.6)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "finetune_hparam_search.png", dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs-dir", default="results/finetune/logs", type=Path)
    ap.add_argument("--fig-dir", default="figures", type=Path)
    args = ap.parse_args(argv)
    args.fig_dir.mkdir(parents=True, exist_ok=True)
    curves(args.logs_dir, args.fig_dir)
    search(args.logs_dir, args.fig_dir)


if __name__ == "__main__":
    main()
