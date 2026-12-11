"""
Fine-tuning of bert-base-uncased with Hugging Face Transformers (assignment 4.3).

Unlike the frozen embeddings, here the weights of BERT are updated for our
task: a new linear layer 768 -> K classes is put on top of the [CLS] output and
the whole network is trained on the training abstracts (raw text, truncated to
512 tokens). This is the code of notebooks/finetune_bert.ipynb (Lucia), packed
into functions so that the central notebook can run it.

Protocol:
    * Each run trains for a number of epochs and evaluates on VALIDATION at the
      end of every epoch; the best epoch (validation macro-F1) is kept.
    * The runs of RUNS[level] are compared by validation macro-F1 and the best
      one is the model of that level (level 2: lr 2e-5 and 5e-5 with 4 epochs;
      since the best epoch was the last one, 5e-5 was repeated with 6 epochs.
      Level 1 reuses the configuration chosen at level 2).
    * The chosen model predicts the TEST split once.

Needs a GPU (about 9 minutes per epoch at level 2 on a Colab T4).

Outputs (in <results-dir>):
    finetune_bert_<level>_test.csv            predictions (projectID, y_true, y_pred)
    finetune_bert_<level>_test_per_class.csv, finetune_bert_<level>_test_confusion.csv
    finetune_bert_<level>_val_runs.csv        best validation macro-F1 of each run
    logs/<run>.json                           trainer.state.log_history of each run
The bootstrap intervals are added afterwards by finetune_ci.py.

Usage:
    python src/finetune_bert.py --level l2 --runs-dir /content/runs
"""

import argparse
import gc
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments)

from evaluation_2 import evaluate, load_label_maps, save_predictions, to_code, to_index

MODEL = "bert-base-uncased"
MAX_LEN = 512
BATCH = 16
SEED = 42
# (learning rate, epochs) tried at each level, in the order they were run
RUNS = {"l2": [(2e-5, 4), (5e-5, 4), (5e-5, 6)],
        "l1": [(5e-5, 6)]}


def run_name(level, lr, epochs):
    """Same names as the original notebook: no suffix for 4 epochs."""
    return f"bert_{level}_lr{lr}" + ("" if epochs == 4 else f"_ep{epochs}")


def load_parts(data_dir, splits_dir):
    df = pd.read_csv(Path(data_dir) / "processed" / "projects_labeled.csv")
    df = df.merge(pd.read_csv(Path(splits_dir) / "splits.csv"), on="projectID")
    return {s: df[df["split"] == s] for s in ["train", "val", "test"]}


def make_ds(part, level, maps, tok):
    """Tokenized dataset: labels as indices 0..K-1, truncation to 512 tokens
    (padding is done per batch by the collator)."""
    ds = Dataset.from_dict({"text": part["summary"].tolist(),
                            "label": to_index(part[f"label_{level}"].values, maps).tolist()})
    return ds.map(lambda b: tok(b["text"], truncation=True, max_length=MAX_LEN),
                  batched=True, remove_columns=["text"])


def train_run(lr, epochs, ds, maps, tok, out_dir):
    """Trains one configuration and returns the trainer with the best epoch loaded."""
    K = len(maps["codes"])

    def compute_metrics(eval_pred):          # called by the Trainer on validation every epoch
        logits, labels = eval_pred
        res = evaluate(to_code(labels, maps), to_code(logits.argmax(-1), maps), maps)
        return {"macro_f1": res["macro_f1"], "accuracy": res["accuracy"]}

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, num_labels=K,
        id2label={i: n for i, n in enumerate(maps["names"])},
        label2id={n: i for i, n in enumerate(maps["names"])})
    warmup = int(0.1 * math.ceil(len(ds["train"]) / BATCH) * epochs)   # 10 % of the steps
    args = TrainingArguments(
        output_dir=str(out_dir), num_train_epochs=epochs, learning_rate=lr,
        warmup_steps=warmup, weight_decay=0.01,
        per_device_train_batch_size=BATCH, per_device_eval_batch_size=64,
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="macro_f1", greater_is_better=True,
        logging_steps=100, fp16=torch.cuda.is_available(), seed=SEED, report_to="none")
    trainer = Trainer(model=model, args=args, train_dataset=ds["train"], eval_dataset=ds["val"],
                      data_collator=DataCollatorWithPadding(tok), compute_metrics=compute_metrics)
    trainer.train()

    # The Trainer did not reload the best checkpoint correctly (LayerNorm gamma/beta
    # names): it is reloaded by hand with from_pretrained and checked on validation.
    best = trainer.state.best_model_checkpoint
    trainer.model = AutoModelForSequenceClassification.from_pretrained(best).to(trainer.args.device)
    val_log = pd.DataFrame([l for l in trainer.state.log_history if "eval_macro_f1" in l])
    check = trainer.evaluate()["eval_macro_f1"]
    print(val_log[["epoch", "eval_loss", "eval_macro_f1", "eval_accuracy"]].to_string(index=False))
    print(f"Best checkpoint: {best} | check: reloaded {check:.4f} "
          f"vs {val_log['eval_macro_f1'].max():.4f} in the history")
    assert abs(check - val_log["eval_macro_f1"].max()) < 1e-3, "The reloaded model is not the best epoch"
    return trainer, float(val_log["eval_macro_f1"].max())


def finetune_level(level, data_dir="data", splits_dir="splits", results_dir="results/finetune",
                   runs_dir="runs"):
    assert torch.cuda.is_available(), "Fine-tuning needs a GPU (Colab: Runtime -> Change runtime type -> T4 GPU)"
    out = Path(results_dir)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    maps = load_label_maps(level, splits_dir=splits_dir)
    parts = load_parts(data_dir, splits_dir)
    tok = AutoTokenizer.from_pretrained(MODEL)
    ds = {s: make_ds(parts[s], level, maps, tok) for s in parts}

    # 1) Every configuration, chosen on validation
    rows, best = [], None
    for lr, epochs in RUNS[level]:
        name = run_name(level, lr, epochs)
        print(f"\n=== {name} ===")
        trainer, f1v = train_run(lr, epochs, ds, maps, tok, Path(runs_dir) / name)
        json.dump(trainer.state.log_history, open(out / "logs" / f"{name}.json", "w"), indent=2)
        rows.append({"run": name, "lr": lr, "epochs": epochs, "f1_val": f1v})
        if best is None or f1v > best[1]:
            best = (trainer, f1v, name)      # the previous best is released
        del trainer
        gc.collect(); torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(out / f"finetune_bert_{level}_val_runs.csv", index=False)
    trainer, f1v, name = best
    print(f"Chosen on validation: {name} (validation macro-F1 {f1v:.4f})")

    # 2) Single prediction of the test split
    pred = trainer.predict(ds["test"]).predictions.argmax(-1)
    y_test = parts["test"][f"label_{level}"].values
    y_pred = to_code(pred, maps)
    res = evaluate(y_test, y_pred, maps)
    print(f"TEST {level}: accuracy {res['accuracy']:.4f} | macro-F1 {res['macro_f1']:.4f}")
    save_predictions(parts["test"]["projectID"].values, y_test, y_pred,
                     out / f"finetune_bert_{level}_test.csv")
    res["per_class"].to_csv(out / f"finetune_bert_{level}_test_per_class.csv", index=False)
    res["confusion"].to_csv(out / f"finetune_bert_{level}_test_confusion.csv")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="l2", choices=["l2", "l1"])
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--splits-dir", default="splits")
    ap.add_argument("--results-dir", default="results/finetune")
    ap.add_argument("--runs-dir", default="runs", help="checkpoints (~1.3 GB each)")
    args = ap.parse_args(argv)
    finetune_level(args.level, args.data_dir, args.splits_dir, args.results_dir, args.runs_dir)


if __name__ == "__main__":
    main()
