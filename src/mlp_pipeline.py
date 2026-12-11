"""MLP en PyTorch, al estilo de la sesion DL2 (Deep networks with PyTorch).

Mismos elementos que el notebook: tensores float32, TensorDataset + DataLoader con
minibatches, nn.Sequential, nn.CrossEntropyLoss (etiquetas enteras), torch.optim
(Adam + weight_decay), net.train() / net.eval() + torch.no_grad(), una funcion
train_net que devuelve las curvas, dropout y early stopping.

Uso (cada uno prepara X como necesite; y = codigos EuroSciVoc, como en evaluation.py):

    from mlp_pipeline import run_mlp
    out = run_mlp(Xtr, ytr, Xva, yva, Xte, yte, maps, name="roberta_mean_l2",
                  ids_test=ids_test, results_dir="fase1/results")
"""
import itertools, json, warnings
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn, optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import f1_score
from evaluation_2 import to_index, to_code, evaluate, save_predictions

GRID = {"hidden_layers": [(256,), (512,), (512, 256)], "dropout": [0.3, 0.5],
        "lr": [1e-3, 3e-4], "weight_decay": [1e-4, 1e-2], "balanced": [False, True]}
GRID_QUICK = {"hidden_layers": [(256,)], "dropout": [0.3, 0.5],
              "lr": [1e-3], "weight_decay": [1e-4], "balanced": [False, True]}


def get_best_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


device = get_best_device()


def to_tensor(X):
    """float32 tensor. Las matrices dispersas (TF-IDF) se pasan a denso."""
    if sp.issparse(X):
        if X.shape[0] * X.shape[1] * 4 > 2e9:
            warnings.warn("Matriz dispersa muy grande al densificar: reduce la dimension (p. ej. SVD).")
        X = X.toarray()
    return torch.tensor(np.asarray(X), dtype=torch.float32)


def build_net(n_in, hidden_layers, n_out, dropout=0.0):
    """nn.Sequential: [Linear -> ReLU -> Dropout] x capas ocultas -> Linear."""
    layers, prev = [], n_in
    for h in hidden_layers:
        layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
        prev = h
    layers.append(nn.Linear(prev, n_out))
    return nn.Sequential(*layers)


def macro_f1(y, pred_labels, n_cls):
    return f1_score(y, pred_labels, average="macro", labels=list(range(n_cls)), zero_division=0)


def train_net(net, train_dl, X_train, y_train, X_val, y_val, n_cls, epochs=100,
              lr=1e-3, weight_decay=0.0, class_weight=None, patience=8, verbose=False):
    """Como train_net del notebook, con early stopping sobre el macro-F1 de validacion.
    Devuelve las curvas y deja en net los pesos de la mejor epoca."""
    loss_func = nn.CrossEntropyLoss()
    loss_func_tr = nn.CrossEntropyLoss(weight=class_weight)
    opt = optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    keys = ("loss_train", "loss_val", "acc_train", "acc_val", "f1_val")
    curves = {k: [] for k in keys}
    best_f1, best_ep, best_state = -1.0, 0, None

    for epoch in range(epochs):
        if verbose:
            print(f"Current epoch: {epoch + 1}  \r", end="")
        net.train()
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            loss = loss_func_tr(net(xb), yb)
            loss.backward()
            opt.step()
            opt.zero_grad()

        net.eval()
        with torch.no_grad():
            pred = net(X_train.to(device))
            curves["loss_train"].append(loss_func(pred, y_train.to(device)).item())
            curves["acc_train"].append((pred.argmax(-1).cpu() == y_train).float().mean().item())
            pred_val = net(X_val.to(device))
            curves["loss_val"].append(loss_func(pred_val, y_val.to(device)).item())
            lab_val = pred_val.argmax(-1).cpu()
            curves["acc_val"].append((lab_val == y_val).float().mean().item())
            f1v = macro_f1(y_val.numpy(), lab_val.numpy(), n_cls)
            curves["f1_val"].append(f1v)

        if f1v > best_f1:
            best_f1, best_ep = f1v, epoch + 1
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        elif epoch + 1 - best_ep >= patience:
            break
    net.load_state_dict(best_state)
    curves = {k: np.array(v) for k, v in curves.items()}
    return curves, best_f1, best_ep


def predict(net, X):
    net.eval()
    with torch.no_grad():
        return net(X.to(device)).argmax(-1).cpu().numpy()


def plot_curves(curves, best_ep, path):
    plt.figure(figsize=(14, 5))
    plt.subplot(1, 2, 1)
    plt.plot(curves["loss_train"], "b"), plt.plot(curves["loss_val"], "r")
    plt.axvline(best_ep - 1, color="gray", ls="--")
    plt.legend(["train", "val", "best epoch"]), plt.title("Cross-entropy loss"), plt.xlabel("epoch")
    plt.subplot(1, 2, 2)
    plt.plot(curves["acc_train"], "b"), plt.plot(curves["acc_val"], "r"), plt.plot(curves["f1_val"], "g")
    plt.axvline(best_ep - 1, color="gray", ls="--")
    plt.legend(["acc train", "acc val", "macro-F1 val"]), plt.title("Accuracy / macro-F1"), plt.xlabel("epoch")
    plt.tight_layout(); plt.savefig(path, dpi=130); plt.close()


def _fit(cfg, Xtr, ytr, Xva, yva, n_cls, seed, epochs, patience, batch):
    torch.manual_seed(seed)
    net = build_net(Xtr.shape[1], cfg["hidden_layers"], n_cls, cfg["dropout"]).to(device)
    cw = None
    if cfg["balanced"]:
        cnt = np.bincount(ytr.numpy(), minlength=n_cls).clip(min=1)
        cw = torch.tensor(len(ytr) / (n_cls * cnt), dtype=torch.float32, device=device)
    g = torch.Generator().manual_seed(seed)
    train_dl = DataLoader(TensorDataset(Xtr, ytr), batch_size=batch, shuffle=True, generator=g)
    curves, f1v, ep = train_net(net, train_dl, Xtr, ytr, Xva, yva, n_cls, epochs=epochs,
                                lr=cfg["lr"], weight_decay=cfg["weight_decay"],
                                class_weight=cw, patience=patience)
    return net, curves, f1v, ep


def run_mlp(Xtr, ytr, Xva, yva, Xte, yte, maps, name="mlp", ids_test=None,
            results_dir="results", grid=None, quick=False, seed=42,
            epochs=100, patience=8, batch=256, n_boot=1000):
    """Busca hiperparametros SOLO en validacion (macro-F1), evalua UNA vez en test."""
    grid = grid or (GRID_QUICK if quick else GRID)
    n_cls = len(maps["codes"])
    out_dir = Path(results_dir); out_dir.mkdir(parents=True, exist_ok=True)
    Xtr, Xva, Xte = to_tensor(Xtr), to_tensor(Xva), to_tensor(Xte)
    ytr, yva, yte = (torch.tensor(to_index(v, maps), dtype=torch.long) for v in (ytr, yva, yte))

    rows, best = [], None
    for vals in itertools.product(*grid.values()):
        cfg = dict(zip(grid, vals))
        net, curves, f1v, ep = _fit(cfg, Xtr, ytr, Xva, yva, n_cls, seed, epochs, patience, batch)
        rows.append({**{k: str(v) for k, v in cfg.items()}, "best_epoch": ep, "f1_val": f1v,
                     "acc_val": float(curves["acc_val"][ep - 1])})
        print(rows[-1], flush=True)
        if best is None or f1v > best[0]:
            best = (f1v, cfg, net, curves, ep)
    pd.DataFrame(rows).sort_values("f1_val", ascending=False).to_csv(out_dir / f"mlp_{name}_val.csv", index=False)

    f1v, cfg, net, curves, ep = best
    pd.DataFrame(curves).to_csv(out_dir / f"mlp_{name}_curves.csv", index_label="epoch")
    plot_curves(curves, ep, out_dir / f"mlp_{name}_curves.png")

    pred = predict(net, Xte)
    yte_np = yte.numpy()
    res = evaluate(to_code(yte_np, maps), to_code(pred, maps), maps)
    rng = np.random.default_rng(seed)
    boots = [macro_f1(yte_np[i], pred[i], n_cls)
             for i in (rng.integers(0, len(pred), len(pred)) for _ in range(n_boot))]
    lo, hi = (float(v) for v in np.percentile(boots, [2.5, 97.5]))
    res["per_class"].to_csv(out_dir / f"mlp_{name}_test_por_clase.csv", index=False)
    res["confusion"].to_csv(out_dir / f"mlp_{name}_test_confusion.csv")
    if ids_test is not None:
        save_predictions(ids_test, to_code(yte_np, maps), to_code(pred, maps), out_dir / f"{name}_mlp_test.csv")
    summary = {"name": name, **{k: str(v) for k, v in cfg.items()}, "best_epoch": ep, "f1_val": f1v,
               "accuracy": res["accuracy"], "macro_f1": res["macro_f1"], "ic95": [lo, hi]}
    json.dump(summary, open(out_dir / f"mlp_{name}_test.json", "w"), indent=2)
    print(f"TEST acc={res['accuracy']:.4f} macroF1={res['macro_f1']:.4f} IC95=[{lo:.4f},{hi:.4f}]")
    return summary
