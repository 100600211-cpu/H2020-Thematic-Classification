"""
Phase 4 - Where do the models fail? (assignment Sections 3 and 4.4)

Two questions, answered with the test predictions of every configuration and,
in detail, for the best one (the fine-tuned BERT):

1. Label ambiguity versus genuine model failure (assignment Section 3).
   Two thirds of the projects have several level-2 areas (all_l2) and the label
   is only the first one. An error whose prediction is ANOTHER area of the same
   project is not really a model failure. Reported as:
       strict accuracy       prediction == label
       "any-area" accuracy   prediction in all_l2
       % of errors due to ambiguity
   (this extends ambiguity.py / ambiguity_pairs.py, made for RoBERTa, to every
   model).

2. Sibling versus unrelated confusions (assignment 4.4). Every error is put in
   exactly one of these categories (ambiguity first):
       ambiguity   the prediction is another area of the project
       sibling     same level-1 parent as the label, but not an area of the project
       unrelated   different level-1 parent
   As a reference, the same shares for a RANDOM predictor that draws classes
   with the training proportions: what we would see if the errors had nothing
   to do with the text.

Plus the most frequent confusion pairs, accuracy by number of areas of the
project, and the confusion matrix of the best configuration, with the classes
grouped by level-1 family so that sibling confusions appear as blocks.

Outputs: results/errors/*.csv, figures/fig_confusion_matrix.png,
         figures/errors_by_type.png

Usage:
    python src/error_analysis.py              # best configuration: finetune
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from compare import CONFIGS, REP_COLORS, load_all, parent_map
from evaluation_2 import load_label_maps

TYPES = ["ambiguity", "sibling", "unrelated"]


def load_areas(data_dir="data"):
    """projectID -> set of level-2 areas of the project (all_l2) and how many."""
    lab = pd.read_csv(Path(data_dir) / "processed" / "projects_labeled.csv",
                      usecols=["projectID", "all_l2", "n_l2"]).set_index("projectID")
    sets = lab["all_l2"].astype(str).str.split("|").apply(lambda l: {int(x) for x in l})
    return sets, lab["n_l2"]


def error_types(y_true, y_pred, areas, parent):
    """'correct' | 'ambiguity' | 'sibling' | 'unrelated' for every project.
    At level 1 there are no siblings (parent=None): only ambiguity or unrelated."""
    out = []
    for t, p, s in zip(y_true, y_pred, areas):
        if t == p:
            out.append("correct")
        elif p in s:
            out.append("ambiguity")
        elif parent is not None and parent[t] == parent[p]:
            out.append("sibling")
        else:
            out.append("unrelated")
    return np.array(out)


def summarize(types):
    err = types[types != "correct"]
    row = {"accuracy": 100 * np.mean(types == "correct"),
           "'any-area' accuracy": 100 * np.mean(np.isin(types, ["correct", "ambiguity"])),
           "errors": len(err)}
    for t in TYPES:
        row[f"% errors: {t}"] = 100 * np.mean(err == t)
    return row


def error_table(preds, areas, parent):
    rows = []
    for k, df in preds.items():
        if k == "baseline":
            continue
        types = error_types(df["y_true"].values, df["y_pred"].values, areas.loc[df["projectID"]].values, parent)
        rows.append({"configuration": CONFIGS[k][2], **summarize(types)})
    return pd.DataFrame(rows).set_index("configuration").round(1)


def random_reference(df, areas, parent, prior, n_rep=20, seed=0):
    """Same figures for a predictor that draws classes with the training proportions."""
    rng = np.random.default_rng(seed)
    codes, p = np.array(list(prior.index)), prior.values
    rows = [summarize(error_types(df["y_true"].values, rng.choice(codes, size=len(df), p=p),
                                  areas.loc[df["projectID"]].values, parent)) for _ in range(n_rep)]
    return pd.Series(pd.DataFrame(rows).mean(), name="(random, train proportions)").round(1)


def accuracy_by_n_areas(preds, n_areas):
    """Accuracy of each configuration by the number of level-2 areas of the project."""
    out = {}
    for k, df in preds.items():
        if k == "baseline":
            continue
        g = np.minimum(n_areas.loc[df["projectID"]].values, 4)
        out[CONFIGS[k][2]] = pd.Series(df["y_true"].values == df["y_pred"].values).groupby(g).mean() * 100
    t = pd.DataFrame(out).T.round(1)
    t.columns = ["1 area", "2 areas", "3 areas", "4+ areas"][:len(t.columns)]
    counts = pd.Series(np.minimum(n_areas.loc[df["projectID"]].values, 4)).value_counts().sort_index()
    t.loc["(test projects)"] = counts.values
    return t


def top_confusions(df, areas, parent, names, k=15):
    """Most frequent (true -> predicted) pairs among the errors, as in ambiguity_pairs.py:
    how many are ambiguous, whether they are siblings, and the base rate (share of
    the projects of the true class that also carry the predicted area)."""
    y, p = df["y_true"].values, df["y_pred"].values
    a = areas.loc[df["projectID"]].values
    types = error_types(y, p, a, parent)
    e = pd.DataFrame({"y_true": y, "y_pred": p, "type": types})[types != "correct"]
    g = e.groupby(["y_true", "y_pred"]).agg(errors=("type", "size"),
                                            ambiguous=("type", lambda s: int((s == "ambiguity").sum())))
    g = (g.reset_index().sort_values(["errors", "y_true", "y_pred"], ascending=[False, True, True], kind="mergesort")
           .head(k).reset_index(drop=True))   # fixed order for ties
    g["% ambiguous"] = (100 * g["ambiguous"] / g["errors"]).round(0)
    g["siblings"] = [parent[t] == parent[q] for t, q in zip(g["y_true"], g["y_pred"])]
    g["base rate %"] = [round(100 * np.mean([q in s for s in a[y == t]]), 1) for t, q in zip(g["y_true"], g["y_pred"])]
    g.insert(0, "true", g["y_true"].map(names))
    g.insert(1, "predicted", g["y_pred"].map(names))
    return g.drop(columns=["y_true", "y_pred"])


def plot_types(table, ref, path):
    """Stacked shares of the error types of each configuration and of the random reference."""
    t = pd.concat([table, ref.to_frame().T])
    cols = [f"% errors: {x}" for x in TYPES]
    colors = ["#1baf7a", "#2a78d6", "#eb6834"]
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(t) + 1.5))
    left = np.zeros(len(t))
    for c, col in zip(cols, colors):
        ax.barh(range(len(t)), t[c], left=left, color=col, label=c.replace("% errors: ", ""))
        for i, (l, v) in enumerate(zip(left, t[c])):
            if v > 6:
                ax.text(l + v / 2, i, f"{v:.0f}", ha="center", va="center", color="white", fontsize=8)
        left += t[c].values
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels(t.index, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of the errors (test, level 2)")
    ax.legend(ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.set_title("What kind of errors? Ambiguity, sibling areas or unrelated areas", loc="left",
                 fontsize=10, fontweight="bold", pad=24)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(df, maps, parent, names_l1, path, title):
    """Row-normalised confusion matrix (style of plot_confusion.py), with the
    classes grouped by level-1 family: sibling confusions fall inside the boxes."""
    codes = sorted(maps["codes"], key=lambda c: (parent[c], c))
    name = dict(zip(maps["codes"], maps["names"]))
    cm = pd.crosstab(df["y_true"], df["y_pred"]).reindex(index=codes, columns=codes, fill_value=0)
    M = cm.values / np.maximum(cm.values.sum(axis=1, keepdims=True), 1)
    n = len(codes)
    short = {"electrical engineering, electronic engineering, information engineering": "electrical & electronic eng.",
             "engineering and technology": "engineering and\ntechnology", "medical and health sciences": "medical and\nhealth sciences"}
    name = {c: short.get(v, v) for c, v in name.items()}
    names_l1 = {c: short.get(v, v) for c, v in names_l1.items()}
    fig, ax = plt.subplots(figsize=(15, 13))
    ax.grid(False)
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=0.8)
    for i in range(n):
        for j in range(n):
            if M[i, j] >= 0.10:
                ax.text(j, i, f"{M[i, j] * 100:.0f}", ha="center", va="center",
                        fontsize=6, color="white" if M[i, j] > 0.45 else "black")
    fam = [parent[c] for c in codes]
    start = 0
    for i in range(1, n + 1):
        if i == n or fam[i] != fam[start]:
            ax.add_patch(plt.Rectangle((start - 0.5, start - 0.5), i - start, i - start,
                                       fill=False, ec="#eb6834", lw=1.5))
            ax.text(n - 0.3, (start + i - 1) / 2, names_l1[fam[start]], fontsize=8, va="center", color="#eb6834")
            start = i
    labels = [f"{name[c]} ({cm.loc[c].sum()})" for c in codes]
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels([name[c] for c in codes], rotation=90, fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class (test projects)")
    ax.set_title(title, loc="left", fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.12, label="share of the true class")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", type=Path)
    ap.add_argument("--best", default="finetune", choices=[k for k in CONFIGS if k != "baseline"])
    ap.add_argument("--out-dir", default="results/errors", type=Path)
    ap.add_argument("--fig-dir", default="figures", type=Path)
    args = ap.parse_args(argv)
    root = args.root
    out, figs = root / args.out_dir, root / args.fig_dir
    out.mkdir(parents=True, exist_ok=True)

    data = root / "data"
    areas, n_areas = load_areas(data)
    parent = parent_map(data)
    areas_l1 = areas.apply(lambda s: {parent[c] for c in s})
    maps2 = load_label_maps("l2", splits_dir=root / "splits")
    maps1 = load_label_maps("l1", splits_dir=root / "splits")
    names2 = dict(zip(maps2["codes"], maps2["names"]))
    names1 = dict(zip(maps1["codes"], maps1["names"]))

    lab = pd.read_csv(data / "processed" / "projects_labeled.csv", usecols=["projectID", "label_l2", "label_l1"])
    train = lab.merge(pd.read_csv(root / "splits" / "splits.csv"), on="projectID").query("split == 'train'")
    prior2 = train["label_l2"].value_counts(normalize=True)
    prior1 = train["label_l1"].value_counts(normalize=True)

    # Level 2: every configuration + random reference
    preds2 = load_all("l2", root)
    t2 = error_table(preds2, areas, parent)
    ref2 = random_reference(preds2[args.best], areas, parent, prior2)
    pd.concat([t2, ref2.to_frame().T]).to_csv(out / "error_types_l2.csv")
    plot_types(t2, ref2, figs / "errors_by_type.png")
    accuracy_by_n_areas(preds2, n_areas).to_csv(out / "accuracy_by_n_areas_l2.csv")

    # Level 1: only ambiguity or not (no siblings with 6 classes)
    preds1 = load_all("l1", root)
    t1 = error_table(preds1, areas_l1, None)
    ref1 = random_reference(preds1[args.best], areas_l1, None, prior1)
    pd.concat([t1, ref1.to_frame().T]).drop(columns=["% errors: sibling"]).to_csv(out / "error_types_l1.csv")

    # Best configuration in detail
    best = preds2[args.best]
    top_confusions(best, areas, parent, names2).to_csv(out / f"top_confusions_{args.best}_l2.csv", index=False)
    plot_confusion(best, maps2, parent, names1, figs / "fig_confusion_matrix.png",
                   f"Confusion matrix of {CONFIGS[args.best][2]} on test, level 2 "
                   "(row-normalised, %; boxes = level-1 families)")
    print(pd.concat([t2, ref2.to_frame().T]).to_string())
    return t2, ref2


if __name__ == "__main__":
    main()
