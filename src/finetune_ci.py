"""
Bootstrap 95 % interval of the fine-tuned BERT test results, computed exactly
as for the other models (evaluation_2.bootstrap_ci: 1,000 resamples of the
test projects, seed 42). The model is not run again: it only reads the test
predictions saved by notebooks/finetune_bert.ipynb.

Writes results/finetune/finetune_bert_{level}_test.json with the same keys as
the other models (accuracy, macro_f1, ic95, ic95_acc).

Usage (from the root of the repository, no GPU needed):
    python src/finetune_ci.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from evaluation_2 import load_label_maps, evaluate, load_predictions

def main(res_dir="results/finetune", splits_dir="splits"):
    RES = Path(res_dir)
    for level in ["l2", "l1"]:
        path = RES / f"finetune_bert_{level}_test.csv"
        if not path.exists():
            print(f"{path} not found, skipped")
            continue
        maps = load_label_maps(level, splits_dir=splits_dir)
        pred = load_predictions(path)
        res = evaluate(pred["y_true"].values, pred["y_pred"].values, maps, ci=True)
        out = {
            "name": f"finetune_bert_{level}",
            "accuracy": res["accuracy"],
            "macro_f1": res["macro_f1"],
            "ic95": list(res["ci"]["macro_f1"]),
            "ic95_acc": list(res["ci"]["accuracy"]),
        }
        with open(RES / f"finetune_bert_{level}_test.json", "w") as f:
            json.dump(out, f, indent=2)
        lo, hi = out["ic95"]
        print(f"{level}: accuracy {out['accuracy']:.4f} | macro-F1 {out['macro_f1']:.4f} "
              f"[IC95 {lo:.4f}, {hi:.4f}]")


if __name__ == "__main__":
    main()
