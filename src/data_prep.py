"""
Phase 1 - Data preparation.

Builds the target variable of the project (Section 3 of the assignment) and the
train / validation / test partition shared by every later phase.

Inputs (not committed to the repository, read from a local folder):
    <data-dir>/projects.xlsx     one row per H2020 project
    <data-dir>/SciVocCodes.xlsx  the EuroSciVoc hierarchy (one row per category)

Outputs:
    <data-dir>/processed/projects_labeled.csv   kept projects with their labels
    splits/splits.csv                           projectID -> train / val / test

Usage:
    python src/data_prep.py --data-dir data
"""

import argparse
import ast
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
VAL_FRAC = 0.15
TEST_FRAC = 0.15


# ---------------------------------------------------------------------------
# 1. Loading
# ---------------------------------------------------------------------------
def load_raw(data_dir: Path):
    projects = pd.read_excel(data_dir / "projects.xlsx")
    scivoc = pd.read_excel(data_dir / "SciVocCodes.xlsx")
    return projects, scivoc


# ---------------------------------------------------------------------------
# 2. The EuroSciVoc hierarchy
# ---------------------------------------------------------------------------
def build_hierarchy(scivoc: pd.DataFrame):
    """
    Turns SciVocCodes.xlsx into two lookup tables.

    `full_code` holds the path from the root to each category, e.g.
    "/23/49/341/325": root 23 (level 1), then 49 (level 2), then 341, then 325.
    So the level of a category is the length of its path, and its level-2
    ancestor is simply the second element of the path.

    Returns
        code2path : {category code -> list of codes from the root to it}
        names     : {category code -> category title}
    Three rows have no numeric `code`; they cannot be referenced by a project,
    so they are ignored.
    """
    sv = scivoc.dropna(subset=["code"]).copy()
    sv["code"] = sv["code"].astype(int)
    # Some paths end with "/" and some do not: strip before splitting.
    sv["path"] = sv["full_code"].str.strip("/").str.split("/").apply(
        lambda parts: [int(p) for p in parts]
    )
    code2path = dict(zip(sv["code"], sv["path"]))
    names = dict(zip(sv["code"], sv["title"]))
    return code2path, names


# ---------------------------------------------------------------------------
# 3. Target construction
# ---------------------------------------------------------------------------
def parse_codes(cell):
    """'[155, 56306972, 325]' (a string) -> [155, 56306972, 325] (a list)."""
    if not isinstance(cell, str):
        return []
    return list(ast.literal_eval(cell))


def label_project(codes, code2path):
    """
    Applies the rule of Section 3 to the codes of one project.

    Codes are visited in the order they appear. A code is valid if its path
    has at least two elements (i.e. it is at level 2 or deeper); level-1 codes
    (roots) have no level-2 ancestor and are skipped. The label is taken from
    the FIRST valid code.

    Returns (label_l2, label_l1, all_l2) or (None, None, []) if no code is valid.
    `all_l2` keeps every distinct level-2 ancestor of the project, in order;
    it is needed later to measure how many errors are due to label ambiguity
    and for the multi-label extension.
    """
    all_l2 = []
    for c in codes:
        path = code2path.get(c)
        if path is None or len(path) < 2:
            continue
        if path[1] not in all_l2:
            all_l2.append(path[1])
    if not all_l2:
        return None, None, []
    first = next(code2path[c] for c in codes
                 if c in code2path and len(code2path[c]) >= 2)
    return first[1], first[0], all_l2


def build_labels(projects, code2path, names):
    df = projects.copy()
    df["codes"] = df["euroSciVocCode"].apply(parse_codes)

    out = df["codes"].apply(lambda cs: label_project(cs, code2path))
    df["label_l2"] = out.str[0]
    df["label_l1"] = out.str[1]
    df["all_l2"] = out.str[2]

    # Diagnostics on why projects are discarded.
    has_codes = df["codes"].str.len() > 0
    has_label = df["label_l2"].notna()
    # The control value of the assignment (90.31%) corresponds to looking only
    # at the FIRST code of each project; we report it for comparison.
    first_is_valid = df["codes"].apply(
        lambda cs: len(cs) > 0 and len(code2path.get(cs[0], [])) >= 2
    )
    stats = {
        "n_projects": len(df),
        "no_codes": int((~has_codes).sum()),
        "codes_but_no_level2": int((has_codes & ~has_label).sum()),
        "kept": int(has_label.sum()),
        "kept_pct": 100 * has_label.mean(),
        "kept_first_code_only": int(first_is_valid.sum()),
        "kept_first_code_only_pct": 100 * first_is_valid.mean(),
    }

    df = df[has_label].copy()
    df["label_l2"] = df["label_l2"].astype(int)
    df["label_l1"] = df["label_l1"].astype(int)
    df["label_l2_name"] = df["label_l2"].map(names)
    df["label_l1_name"] = df["label_l1"].map(names)
    df["n_l2"] = df["all_l2"].str.len()
    return df, stats


# ---------------------------------------------------------------------------
# 4. Derived metadata (for the exploratory analysis and the extension)
# ---------------------------------------------------------------------------
def add_metadata(df):
    df["start_year"] = df["startDate"].dt.year
    df["duration_months"] = (
        (df["endDate"] - df["startDate"]).dt.days / 30.44
    ).round(1)
    # countryContr looks like "BE|318125.0 DE|175000.0 ..."
    df["n_countries"] = df["countryContr"].fillna("").str.split().str.len()
    df["summary_words"] = df["summary"].str.split().str.len()
    return df


# ---------------------------------------------------------------------------
# 5. Train / validation / test partition
# ---------------------------------------------------------------------------
def make_splits(df, seed=SEED, val_frac=VAL_FRAC, test_frac=TEST_FRAC):
    """
    Stratified 70/15/15 split by the level-2 label, so every class keeps the
    same proportion in the three parts.

    A few projects share exactly the same summary (follow-up projects of the
    same consortium). If one copy ended in train and the other in test, the
    model would be evaluated on a text it has already seen. To avoid that, the
    split is done over UNIQUE summaries and every project inherits the split of
    its summary.
    """
    uniq = df.drop_duplicates("summary")[["summary", "label_l2"]]
    rest, test = train_test_split(
        uniq, test_size=test_frac, stratify=uniq["label_l2"], random_state=seed
    )
    train, val = train_test_split(
        rest, test_size=val_frac / (1 - test_frac),
        stratify=rest["label_l2"], random_state=seed
    )
    split_of = {s: "train" for s in train["summary"]}
    split_of.update({s: "val" for s in val["summary"]})
    split_of.update({s: "test" for s in test["summary"]})
    return pd.DataFrame({
        "projectID": df["projectID"].values,
        "split": df["summary"].map(split_of).values,
    })


# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data", type=Path)
    ap.add_argument("--splits-dir", default="splits", type=Path)
    args = ap.parse_args(argv)

    projects, scivoc = load_raw(args.data_dir)
    code2path, names = build_hierarchy(scivoc)
    df, stats = build_labels(projects, code2path, names)
    df = add_metadata(df)
    splits = make_splits(df)

    print("Projects in the file:            ", stats["n_projects"])
    print("  without any EuroSciVoc code:   ", stats["no_codes"])
    print("  with codes, none at level >= 2:", stats["codes_but_no_level2"])
    print(f"Kept (first valid code):          {stats['kept']} "
          f"({stats['kept_pct']:.2f}%)")
    print(f"Kept (first code only, control):  {stats['kept_first_code_only']} "
          f"({stats['kept_first_code_only_pct']:.2f}%)")
    print("Level-2 classes:", df["label_l2"].nunique(),
          "| Level-1 classes:", df["label_l1"].nunique())
    print(splits["split"].value_counts().to_string())

    out_dir = args.data_dir / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["projectID", "acronym", "title", "summary",
            "label_l2", "label_l2_name", "label_l1", "label_l1_name",
            "all_l2", "n_l2", "startDate", "endDate", "start_year",
            "duration_months", "totalCost", "ecMaxContribution",
            "coordinatorCountry", "n_countries", "fundingScheme",
            "summary_words", "publicationID", "patentID"]
    save = df[cols].copy()
    save["all_l2"] = save["all_l2"].apply(lambda l: "|".join(map(str, l)))
    save.to_csv(out_dir / "projects_labeled.csv", index=False)

    args.splits_dir.mkdir(parents=True, exist_ok=True)
    splits.to_csv(args.splits_dir / "splits.csv", index=False)


if __name__ == "__main__":
    main()
