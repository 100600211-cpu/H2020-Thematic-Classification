"""
Fixed numbering of the classes, shared by every model of the project.

Neural networks (PyTorch, Hugging Face) need the classes numbered 0..K-1, while
the labels in projects_labeled.csv are EuroSciVoc codes (33, 35, 49, ...).
This script fixes that numbering ONCE, so that every member of the team uses
the same one: class index i is the i-th code in increasing order.

Output:
    splits/label_maps.json
        {"l2": {"codes": [...], "names": [...]},
         "l1": {"codes": [...], "names": [...]}}
    The position of a code in "codes" is its class index.

Usage:
    python src/make_label_maps.py --data-dir data
"""

import argparse
import json
from pathlib import Path

import pandas as pd


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data", type=Path)
    ap.add_argument("--splits-dir", default="splits", type=Path)
    args = ap.parse_args(argv)

    df = pd.read_csv(args.data_dir / "processed" / "projects_labeled.csv",
                     usecols=["label_l2", "label_l2_name",
                              "label_l1", "label_l1_name"])

    maps = {}
    for lvl in ["l2", "l1"]:
        pairs = (df[[f"label_{lvl}", f"label_{lvl}_name"]]
                 .drop_duplicates()
                 .sort_values(f"label_{lvl}"))
        maps[lvl] = {
            "codes": pairs[f"label_{lvl}"].astype(int).tolist(),
            "names": pairs[f"label_{lvl}_name"].tolist(),
        }
        print(f"{lvl}: {len(maps[lvl]['codes'])} classes")

    args.splits_dir.mkdir(parents=True, exist_ok=True)
    with open(args.splits_dir / "label_maps.json", "w") as f:
        json.dump(maps, f, indent=2)


if __name__ == "__main__":
    main()
