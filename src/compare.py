"""
Phase 4 - Comparative evaluation of every configuration (assignment 4.4).

Everything is computed from the test predictions saved by each model
(projectID, y_true, y_pred as EuroSciVoc codes), so all the configurations are
measured in exactly the same way, on exactly the same 4,800 test projects:

  * comparison_table: accuracy, macro-F1 and weighted-F1 with 95 % bootstrap
    intervals (evaluation_2.bootstrap_ci, 1,000 resamples, seed 42).
  * per_class_f1: F1 of every class for every configuration.
  * pairwise_table: PAIRED significance tests for every pair of configurations,
    on the same test projects:
        - accuracy: exact McNemar test (only the projects where the two models
          disagree count);
        - macro-F1: paired bootstrap of the difference (the same resamples for
          both models).
    The p-values are corrected with Holm-Bonferroni (21 comparisons per level).
    For each pair it also gives the MINIMUM SIGNIFICANT DIFFERENCE: how large
    the difference would have to be to be significant (McNemar: 1.96*sqrt(d)/n,
    with d discordant projects; bootstrap: 1.96 * sd of the difference).
  * ranking_by_level: does the ranking of the three representations change
    between level 2 (39 classes) and level 1 (6 classes)?
  * collapsed_vs_direct: the level-2 predictions mapped to their level-1
    parent, compared with the models trained directly on level 1.

Outputs: results/comparison/*.csv and figures/comparison_*.png

Usage:
    python src/compare.py
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score

from evaluation_2 import N_BOOT, SEED, bootstrap_ci, evaluate, load_label_maps

Z95 = 1.959963984540054
ALPHA = 0.05

# key -> (representation, model, label, prediction file with {level})
CONFIGS = {
    "baseline":     ("—", "Majority class", "Majority class", None),
    "tfidf_logreg": ("TF-IDF", "LogReg", "TF-IDF + LogReg", "results/tfidf/tfidf_logreg_{level}_test.csv"),
    "tfidf_mlp":    ("TF-IDF", "MLP", "TF-IDF + MLP", "results/tfidf/tfidf_svd500_{level}_mlp_test.csv"),
    "w2v_logreg":   ("Word2Vec", "LogReg", "W2V + LogReg", "results/word2vec/w2v_logreg_{level}_test.csv"),
    "w2v_mlp":      ("Word2Vec", "MLP", "W2V + MLP", "results/word2vec/w2v_{level}_mlp_test.csv"),
    "bert_logreg":  ("BERT frozen", "LogReg", "BERT frozen + LogReg", "results/bert/bert_logreg_{level}_test.csv"),
    "bert_mlp":     ("BERT frozen", "MLP", "BERT frozen + MLP", "results/bert/bert_mean_{level}_mlp_test.csv"),
    "finetune":     ("BERT fine-tuned", "Fine-tuning", "BERT fine-tuning", "results/finetune/finetune_bert_{level}_test.csv"),
}
REP_COLORS = {"—": "#9a9893", "TF-IDF": "#2a78d6", "Word2Vec": "#1baf7a",
              "BERT frozen": "#eb6834", "BERT fine-tuned": "#8a4fd0"}
LEVEL_NAME = {"l2": "level 2 (39 classes)", "l1": "level 1 (6 classes)"}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def majority_predictions(level, data_dir="data", splits_dir="splits"):
    """Baseline: always the most frequent class of the TRAINING split."""
    lab = pd.read_csv(Path(data_dir) / "processed" / "projects_labeled.csv",
                      usecols=["projectID", f"label_{level}"])
    df = lab.merge(pd.read_csv(Path(splits_dir) / "splits.csv"), on="projectID")
    majority = df.loc[df["split"] == "train", f"label_{level}"].mode()[0]
    test = df[df["split"] == "test"].sort_values("projectID")
    return pd.DataFrame({"projectID": test["projectID"].values,
                         "y_true": test[f"label_{level}"].values, "y_pred": majority})


def load_all(level, root=".", keys=None, data_dir="data", splits_dir="splits"):
    """{key: DataFrame(projectID, y_true, y_pred)} sorted by projectID, checking
    that every configuration has the same test projects and the same labels.
    Configurations whose file does not exist yet are skipped with a warning."""
    root = Path(root)
    out = {}
    for k in keys or CONFIGS:
        path = CONFIGS[k][3]
        if path is None:
            df = majority_predictions(level, root / data_dir, root / splits_dir)
        else:
            f = root / path.format(level=level)
            if not f.exists():
                print(f"[warning] {f} is missing: '{CONFIGS[k][2]}' is left out of the {level} comparison")
                continue
            df = pd.read_csv(f).sort_values("projectID").reset_index(drop=True)
        out[k] = df
    ref = next(iter(out.values()))
    for k, df in out.items():
        assert (df["projectID"].values == ref["projectID"].values).all(), f"{k}: different test projects"
        assert (df["y_true"].values == ref["y_true"].values).all(), f"{k}: distintas etiquetas"
    return out


# ---------------------------------------------------------------------------
# Metrics of each configuration
# ---------------------------------------------------------------------------
def comparison_table(preds, maps, configs=CONFIGS):
    rows = []
    for k, df in preds.items():
        rep, model, label, _ = configs[k]
        r = evaluate(df["y_true"].values, df["y_pred"].values, maps, ci=True)
        wf1 = f1_score(df["y_true"], df["y_pred"], labels=maps["codes"], average="weighted", zero_division=0)
        rows.append({"configuration": label, "representation": rep, "model": model,
                     "accuracy": 100 * r["accuracy"],
                     "acc IC95 low": 100 * r["ci"]["accuracy"][0], "acc IC95 high": 100 * r["ci"]["accuracy"][1],
                     "macro-F1": 100 * r["macro_f1"],
                     "mF1 IC95 low": 100 * r["ci"]["macro_f1"][0], "mF1 IC95 high": 100 * r["ci"]["macro_f1"][1],
                     "weighted-F1": 100 * wf1})
    return pd.DataFrame(rows).set_index("configuration").round(2)


def per_class_f1(preds, maps, configs=CONFIGS):
    """Rows: classes (with their test support), columns: configurations."""
    out = {}
    for k, df in preds.items():
        pc = evaluate(df["y_true"].values, df["y_pred"].values, maps)["per_class"]
        out[configs[k][2]] = (100 * pc.set_index("name")["f1"]).round(1)
    t = pd.DataFrame(out)
    sup = evaluate(df["y_true"].values, df["y_pred"].values, maps)["per_class"].set_index("name")["support"]
    t.insert(0, "support", sup)
    return t.sort_values("support", ascending=False)


# ---------------------------------------------------------------------------
# Paired tests
# ---------------------------------------------------------------------------
def bootstrap_indices(n, n_boot=N_BOOT, seed=SEED):
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def fast_macro_f1(t_idx, p_idx, K):
    """Macro-F1 of many bootstrap resamples at once (rows of t_idx / p_idx are
    class indices 0..K-1). F1_c = 2TP / (2TP + FP + FN), 0 for a class that is
    neither present nor predicted (as evaluate() with zero_division=0)."""
    B = t_idx.shape[0]
    offs = (np.arange(B) * K)[:, None]
    t, p = (t_idx + offs).ravel(), (p_idx + offs).ravel()
    n_true = np.bincount(t, minlength=B * K).reshape(B, K)
    n_pred = np.bincount(p, minlength=B * K).reshape(B, K)
    tp = np.bincount(t[t == p], minlength=B * K).reshape(B, K)
    den = n_true + n_pred
    return np.divide(2 * tp, den, out=np.zeros(den.shape), where=den > 0).mean(axis=1)


def mcnemar(y_true, pred_a, pred_b):
    """Exact McNemar: among the projects where only one of the two models is
    right, are A's wins more than the 50/50 expected if both were equal?"""
    a_ok, b_ok = pred_a == y_true, pred_b == y_true
    only_a, only_b = int(np.sum(a_ok & ~b_ok)), int(np.sum(~a_ok & b_ok))
    d = only_a + only_b
    p = binomtest(min(only_a, only_b), d, 0.5).pvalue if d else 1.0
    return only_a, only_b, p


def paired_test(y_true, pred_a, pred_b, maps, idx):
    code2idx = maps["code2idx"]
    K = len(maps["codes"])
    t = np.array([code2idx[int(c)] for c in y_true])
    a = np.array([code2idx[int(c)] for c in pred_a])
    b = np.array([code2idx[int(c)] for c in pred_b])
    n = len(t)
    only_a, only_b, p_mc = mcnemar(t, a, b)
    diffs = fast_macro_f1(t[idx], a[idx], K) - fast_macro_f1(t[idx], b[idx], K)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_boot = min(1.0, 2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)))
    mf1 = lambda p: f1_score(t, p, labels=list(range(K)), average="macro", zero_division=0)
    return {"Δ acc": 100 * (np.mean(a == t) - np.mean(b == t)),
            "only A right": only_a, "only B right": only_b, "McNemar p": p_mc,
            "min. signif. Δ acc": 100 * Z95 * np.sqrt(only_a + only_b) / n,
            "Δ macro-F1": 100 * (mf1(a) - mf1(b)),
            "Δ mF1 IC95 low": 100 * lo, "Δ mF1 IC95 high": 100 * hi,
            "min. signif. Δ mF1": 100 * Z95 * diffs.std(ddof=1), "bootstrap p": p_boot}


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values: controls the probability of at least
    one false positive in the whole table of comparisons."""
    p = np.asarray(pvalues, dtype=float)
    m, order = len(p), np.argsort(p)
    adj, running = np.empty(m), 0.0
    for k, i in enumerate(order):
        running = max(running, (m - k) * p[i])
        adj[i] = min(1.0, running)
    return adj


def pairwise_table(preds, maps, include_baseline=False, configs=CONFIGS):
    """Every pair (A, B), oriented so that A has the higher macro-F1."""
    keys = [k for k in preds if include_baseline or k != "baseline"]
    y = preds[keys[0]]["y_true"].values
    mf1 = {k: f1_score(y, preds[k]["y_pred"], labels=maps["codes"], average="macro", zero_division=0)
           for k in keys}
    idx = bootstrap_indices(len(y))
    rows = []
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            A, B = (a, b) if mf1[a] >= mf1[b] else (b, a)
            r = paired_test(y, preds[A]["y_pred"].values, preds[B]["y_pred"].values, maps, idx)
            rows.append({"A": configs[A][2], "B": configs[B][2], **r})
    t = pd.DataFrame(rows)
    t["McNemar p (Holm)"] = holm(t["McNemar p"])
    t["bootstrap p (Holm)"] = holm(t["bootstrap p"])
    t["acc signif. (Holm)"] = t["McNemar p (Holm)"] < ALPHA
    t["mF1 signif. (Holm)"] = t["bootstrap p (Holm)"] < ALPHA
    return t


def min_signif_summary(pairs):
    """How large a difference has to be to mean something (median, min, max over the pairs)."""
    out = {}
    for col in ["min. signif. Δ acc", "min. signif. Δ mF1"]:
        out[col] = {"median": pairs[col].median(), "min": pairs[col].min(), "max": pairs[col].max()}
    return pd.DataFrame(out).T.round(2)


# ---------------------------------------------------------------------------
# Level 2 versus level 1
# ---------------------------------------------------------------------------
def ranking_by_level(tables, pairs):
    """Best configuration of each representation at each level, its rank, and
    whether its macro-F1 difference with the NEXT representation in the ranking
    is significant (paired bootstrap, Holm): a change of order between two
    representations only means something if that difference is significant."""
    cols = {}
    for level, t in tables.items():
        t = t[t["representation"] != "—"]
        best = t.loc[t.groupby("representation")["macro-F1"].idxmax()]
        best = best.sort_values("macro-F1", ascending=False)
        p = pairs[level].set_index(["A", "B"])
        nxt = []
        for a, b in zip(best.index, list(best.index[1:]) + [None]):
            if b is None:
                nxt.append("")
            else:
                r = p.loc[(a, b)] if (a, b) in p.index else p.loc[(b, a)]
                nxt.append(f"{abs(r['Δ macro-F1']):+.1f} ({'signif.' if r['mF1 signif. (Holm)'] else 'n.s.'})")
        cols[(level, "best configuration")] = pd.Series(best.index, index=best["representation"])
        cols[(level, "macro-F1")] = pd.Series(best["macro-F1"].values, index=best["representation"])
        cols[(level, "rank")] = pd.Series(range(1, len(best) + 1), index=best["representation"])
        cols[(level, "Δ vs next")] = pd.Series(nxt, index=best["representation"])
    return pd.DataFrame(cols).sort_values(("l2", "rank"))


def parent_map(data_dir="data"):
    """{level-2 code -> level-1 code} for EVERY level-2 category of the hierarchy
    (some secondary areas of all_l2 are never the label of any project)."""
    from data_prep import build_hierarchy
    code2path, _ = build_hierarchy(pd.read_excel(Path(data_dir) / "SciVocCodes.xlsx"))
    return {p[1]: p[0] for p in code2path.values() if len(p) >= 2}


def collapsed_vs_direct(preds_l2, preds_l1, maps_l1, parent):
    """Level-1 macro-F1 of each configuration: trained directly on the 6 classes,
    or trained on the 39 classes and its prediction replaced by the parent."""
    rows = []
    for k in preds_l2:
        if k == "baseline" or k not in preds_l1:
            continue
        d2, d1 = preds_l2[k], preds_l1[k]
        assert (d2["projectID"].values == d1["projectID"].values).all()
        collapsed = d2["y_pred"].map(parent).values
        y1 = d1["y_true"].values
        mf1 = lambda p: 100 * f1_score(y1, p, labels=maps_l1["codes"], average="macro", zero_division=0)
        rows.append({"configuration": CONFIGS[k][2], "direct (6 classes)": mf1(d1["y_pred"].values),
                     "collapsed from level 2": mf1(collapsed),
                     "accuracy direct": 100 * np.mean(d1["y_pred"].values == y1),
                     "accuracy collapsed": 100 * np.mean(collapsed == y1)})
    t = pd.DataFrame(rows).set_index("configuration")
    t["Δ macro-F1 (collapsed − direct)"] = t["collapsed from level 2"] - t["direct (6 classes)"]
    return t.round(2)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_comparison(tables, path):
    """Test macro-F1 and accuracy of every configuration, with 95 % intervals, per level."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.5))
    for j, (level, t) in enumerate(tables.items()):
        for i, (metric, lo, hi) in enumerate([("macro-F1", "mF1 IC95 low", "mF1 IC95 high"),
                                              ("accuracy", "acc IC95 low", "acc IC95 high")]):
            ax = axes[i, j]
            colors = [REP_COLORS[r] for r in t["representation"]]
            y = np.arange(len(t))
            ax.barh(y, t[metric], color=colors, alpha=0.85)
            ax.errorbar(t[metric], y, xerr=[t[metric] - t[lo], t[hi] - t[metric]],
                        fmt="none", ecolor="#0b0b0b", capsize=3, lw=1)
            for yi, v in zip(y, t[hi]):
                ax.text(v + 1, yi, f"{t[metric].iloc[yi]:.1f}", va="center", fontsize=8)
            ax.set_yticks(y)
            ax.set_yticklabels(t.index, fontsize=9)
            ax.invert_yaxis()
            ax.set_xlim(0, 100)
            ax.set_title(f"{metric} (test), {LEVEL_NAME[level]}", loc="left", fontsize=10, fontweight="bold")
            ax.grid(axis="x", alpha=0.3)
    fig.suptitle("Comparison of every configuration on the test split (bars: 95 % bootstrap interval)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_significance(pairs, labels, path, title):
    """Matrix of macro-F1 differences (row − column); significant ones after Holm in bold."""
    M = pd.DataFrame(np.nan, index=labels, columns=labels)
    S = pd.DataFrame(False, index=labels, columns=labels)
    for _, r in pairs.iterrows():
        M.loc[r["A"], r["B"]], M.loc[r["B"], r["A"]] = r["Δ macro-F1"], -r["Δ macro-F1"]
        S.loc[r["A"], r["B"]] = S.loc[r["B"], r["A"]] = r["mF1 signif. (Holm)"]
    lim = np.nanmax(np.abs(M.values))
    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(M.values, cmap="RdBu", vmin=-lim, vmax=lim)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if i != j:
                v = M.iat[i, j]
                ax.text(j, i, f"{v:+.1f}" + ("" if S.iat[i, j] else "\n(n.s.)"), ha="center", va="center",
                        fontsize=8, fontweight="bold" if S.iat[i, j] else "normal")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.04, label="Δ macro-F1 (row − column), points")
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_per_class(pc, path, title):
    """Heat map of the per-class F1 (classes sorted by test support)."""
    data = pc.drop(columns=["support", "Majority class"], errors="ignore")
    fig, ax = plt.subplots(figsize=(10, 0.28 * len(data) + 1.8))
    im = ax.imshow(data.values, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data.iat[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7,
                    color="white" if v > 60 else "black")
    ax.set_xticks(range(data.shape[1]))
    ax.set_xticklabels(data.columns, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(data.shape[0]))
    ax.set_yticklabels([f"{n} ({s})" for n, s in zip(data.index, pc["support"])], fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.03, label="F1 (%)")
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", type=Path, help="project folder")
    ap.add_argument("--out-dir", default="results/comparison", type=Path)
    ap.add_argument("--fig-dir", default="figures", type=Path)
    args = ap.parse_args(argv)
    root = args.root
    out, figs = root / args.out_dir, root / args.fig_dir
    out.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)

    maps, preds, tables, pairs = {}, {}, {}, {}
    for level in ["l2", "l1"]:
        maps[level] = load_label_maps(level, splits_dir=root / "splits")
        preds[level] = load_all(level, root)
        tables[level] = comparison_table(preds[level], maps[level])
        tables[level].to_csv(out / f"comparison_{level}.csv")
        pc = per_class_f1(preds[level], maps[level])
        pc.to_csv(out / f"per_class_f1_{level}.csv")
        pairs[level] = pairwise_table(preds[level], maps[level])
        pairs[level].to_csv(out / f"pairwise_{level}.csv", index=False)
        min_signif_summary(pairs[level]).to_csv(out / f"min_signif_diff_{level}.csv")
        labels = [CONFIGS[k][2] for k in preds[level] if k != "baseline"]
        plot_significance(pairs[level], labels, figs / f"comparison_significance_{level}.png",
                          f"Paired bootstrap of macro-F1, {LEVEL_NAME[level]} (n.s. = not significant after Holm)")
        plot_per_class(pc, figs / f"comparison_per_class_f1_{level}.png",
                       f"Per-class F1 on test, {LEVEL_NAME[level]} (classes sorted by test support)")
        n_sig = int(pairs[level]["mF1 signif. (Holm)"].sum())
        print(f"{level}: {n_sig}/{len(pairs[level])} macro-F1 differences significant after Holm")
    plot_comparison(tables, figs / "comparison_test.png")
    ranking_by_level(tables, pairs).to_csv(out / "ranking_by_level.csv")
    collapsed_vs_direct(preds["l2"], preds["l1"], maps["l1"], parent_map(root / "data")
                        ).to_csv(out / "collapsed_vs_direct_l1.csv")
    return tables, pairs


if __name__ == "__main__":
    main()
