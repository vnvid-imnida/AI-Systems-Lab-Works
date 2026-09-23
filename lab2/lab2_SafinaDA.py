"""Лабораторная работа №2. Нейронные сети.

Один нейрон на nn_0.csv и nn_1.csv, многослойная сеть для nn_1.csv
и свёрточный классификатор MNIST. Графики сохраняются в figures/,
числа для отчёта — в results.json.
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
DATA = ROOT / "data"
SEED = 42
MAX_EPOCHS = 400
PATIENCE = 40

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 140


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    x = np.array([[float(r["X1"]), float(r["X2"])] for r in rows], dtype=np.float64)
    y = np.array([int(float(r["class"])) for r in rows], dtype=np.int64)
    return x, y


def standardize(x: np.ndarray, mu: np.ndarray | None = None, sigma: np.ndarray | None = None):
    if mu is None:
        mu = x.mean(axis=0)
    if sigma is None:
        sigma = x.std(axis=0)
        sigma = np.where(sigma < 1e-8, 1.0, sigma)
    return (x - mu) / sigma, mu, sigma


def to_01(y: np.ndarray) -> np.ndarray:
    return ((y + 1) / 2).astype(np.float64)


class SingleNeuron(nn.Module):
    """Один нейрон: линейная комбинация двух признаков и функция активации."""

    def __init__(self, activation: str):
        super().__init__()
        self.activation = activation
        self.fc = nn.Linear(2, 1)

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x).squeeze(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.logits(x)
        if self.activation == "sigmoid":
            return z
        if self.activation == "tanh":
            return torch.tanh(z)
        if self.activation == "relu":
            return torch.relu(z)
        raise ValueError(self.activation)


def predict_classes(model: SingleNeuron, x: torch.Tensor) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        raw = model(x)
        if model.activation == "tanh":
            pred01 = (raw >= 0).long()
        else:
            # sigmoid: сырой выход — логит; relu сравнивается с порогом 0.5
            pred01 = (raw >= 0).long() if model.activation == "sigmoid" else (raw >= 0.5).long()
    labels = np.where(pred01.numpy() == 1, 1, -1)
    return labels


def accuracy_of(model: SingleNeuron, x: torch.Tensor, y: np.ndarray) -> float:
    pred = predict_classes(model, x)
    return float((pred == y).mean())


def make_optimizer(name: str, params, lr: float):
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr)
    if name == "momentum":
        return torch.optim.SGD(params, lr=lr, momentum=0.9)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr)
    if name == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr)
    raise ValueError(name)


def loss_fn(activation: str):
    if activation == "sigmoid":
        return nn.BCEWithLogitsLoss()
    return nn.MSELoss()


def targets_for(activation: str, y: np.ndarray, y01: np.ndarray) -> torch.Tensor:
    if activation == "tanh":
        return torch.tensor(y, dtype=torch.float32)
    return torch.tensor(y01, dtype=torch.float32)


def train_neuron(x: np.ndarray, y: np.ndarray, activation: str, optimizer: str, lr: float) -> dict:
    set_seed(SEED)
    model = SingleNeuron(activation)
    opt = make_optimizer(optimizer, model.parameters(), lr)
    criterion = loss_fn(activation)
    xt = torch.tensor(x, dtype=torch.float32)
    yt = targets_for(activation, y, to_01(y))

    history_loss: list[float] = []
    history_acc: list[float] = []
    best_acc = -1.0
    epoch_best = 0
    best_loss = float("inf")
    stall = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        opt.zero_grad()
        out = model(xt)
        loss = criterion(out, yt)
        if torch.isnan(loss):
            break
        loss.backward()
        opt.step()

        acc = accuracy_of(model, xt, y)
        loss_value = float(loss.item())
        history_loss.append(loss_value)
        history_acc.append(acc)
        if acc > best_acc + 1e-12:
            best_acc = acc
            epoch_best = epoch
        # Плато потерь, а не точности: у логистической регрессии точность
        # может упасть, пока правдоподобие ещё улучшается.
        if loss_value < best_loss - 1e-4:
            best_loss = loss_value
            stall = 0
        else:
            stall += 1
        if stall >= PATIENCE and epoch >= 40:
            break

    weight = model.fc.weight.detach().numpy().ravel()
    bias = float(model.fc.bias.detach().numpy().ravel()[0])
    final_loss = history_loss[-1] if history_loss else None
    return {
        "activation": activation,
        "optimizer": optimizer,
        "lr": lr,
        "epochs_trained": len(history_loss),
        "epoch_best": epoch_best,
        "accuracy": best_acc,
        "accuracy_final": accuracy_of(model, xt, y) if history_loss else None,
        "loss": final_loss,
        "weights": [float(weight[0]), float(weight[1])],
        "bias": bias,
        "history_loss": history_loss,
        "history_acc": history_acc,
        "model": model,
    }


def best_by_group(runs: list[dict]) -> list[dict]:
    """Для каждой пары (активация, оптимизатор) оставляет лучший learning rate."""
    grouped: dict[tuple[str, str], dict] = {}
    for run in runs:
        key = (run["activation"], run["optimizer"])
        prev = grouped.get(key)
        rank = (run["accuracy_final"] or -1, run["accuracy"], -(run["epoch_best"] or 10**9))
        prev_rank = None if prev is None else (prev["accuracy_final"] or -1, prev["accuracy"], -(prev["epoch_best"] or 10**9))
        if prev is None or rank > prev_rank:
            grouped[key] = run
    order_act = ["sigmoid", "tanh", "relu"]
    order_opt = ["sgd", "momentum", "adam", "rmsprop"]
    return [grouped[(a, o)] for a in order_act for o in order_opt if (a, o) in grouped]


def pick_overall(runs: list[dict]) -> dict:
    usable = [r for r in runs if r["loss"] is not None and r["activation"] != "relu"]

    def key(r):
        return (r["accuracy_final"] or -1, r["accuracy"], -r["epoch_best"])

    return max(usable or runs, key=key)


class MLP(nn.Module):
    def __init__(self, hidden: list[int], activation: str):
        super().__init__()
        act = nn.ReLU if activation == "relu" else nn.Tanh
        layers: list[nn.Module] = []
        prev = 2
        for h in hidden:
            layers.append(nn.Linear(prev, h))
            layers.append(act())
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


def train_mlp(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray | None,
    y_val: np.ndarray | None,
    hidden: list[int],
    activation: str,
    optimizer: str,
    lr: float,
    max_epochs: int = 500,
) -> dict:
    set_seed(SEED)
    model = MLP(hidden, activation)
    opt = make_optimizer(optimizer, model.parameters(), lr)
    criterion = nn.BCEWithLogitsLoss()
    xt = torch.tensor(x_train, dtype=torch.float32)
    yt = torch.tensor(to_01(y_train), dtype=torch.float32)
    xv = torch.tensor(x_val, dtype=torch.float32) if x_val is not None else None
    yv = y_val

    best_state = None
    best_score = -1.0
    best_loss = float("inf")
    best_epoch = 0
    stall = 0
    hist_train, hist_val = [], []

    for epoch in range(1, max_epochs + 1):
        model.train()
        opt.zero_grad()
        loss = criterion(model(xt), yt)
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            train_pred = torch.where(model(xt) >= 0, 1, -1).numpy()
            train_acc = float((train_pred == y_train).mean())
            train_loss = float(criterion(model(xt), yt).item())
            if xv is not None:
                val_pred = torch.where(model(xv) >= 0, 1, -1).numpy()
                val_acc = float((val_pred == yv).mean())
                val_loss = float(criterion(model(xv), torch.tensor(to_01(yv), dtype=torch.float32)).item())
            else:
                val_acc, val_loss = train_acc, train_loss
        hist_train.append(train_loss)
        hist_val.append(val_loss)

        if val_acc > best_score + 1e-12:
            best_score = val_acc
            best_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            stall = 0
        elif val_loss < best_loss - 1e-4 and val_acc >= best_score - 1e-12:
            best_loss = val_loss
            stall = 0
        else:
            stall += 1
        if stall >= PATIENCE and epoch >= 60:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return {
        "hidden": hidden,
        "activation": activation,
        "optimizer": optimizer,
        "lr": lr,
        "epoch_best": best_epoch,
        "epochs_trained": len(hist_train),
        "train_accuracy": train_acc if best_state is None else None,
        "val_accuracy": best_score,
        "val_loss": best_loss,
        "history_train": hist_train,
        "history_val": hist_val,
        "model": model,
    }


def mlp_accuracy(model: MLP, x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    xt = torch.tensor(x, dtype=torch.float32)
    yt = torch.tensor(to_01(y), dtype=torch.float32)
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    with torch.no_grad():
        logits = model(xt)
        pred = torch.where(logits >= 0, 1, -1).numpy()
        acc = float((pred == y).mean())
        loss = float(criterion(logits, yt).item())
    return acc, loss


class MnistCNN(nn.Module):
    """Две свёртки 5×5, пулинг 2×2, полносвязный классификатор на 10 цифр."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=5, padding=2)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
        self.drop = nn.Dropout(0.25)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = self.drop(torch.relu(self.fc1(x)))
        return self.fc2(x)

    def maps(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a1 = torch.relu(self.conv1(x))
        p1 = self.pool(a1)
        a2 = torch.relu(self.conv2(p1))
        return a1, a2


def scatter_datasets(sets: dict[str, tuple[np.ndarray, np.ndarray]], path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.6))
    titles = {
        "nn_0": "nn_0: два раздельных облака",
        "nn_0a": "nn_0a: та же геометрия",
        "nn_1": "nn_1: классы перемешаны",
    }
    for ax, (name, (x, y)) in zip(axes, sets.items()):
        for label, color in ((-1, "#c0392b"), (1, "#2980b9")):
            m = y == label
            ax.scatter(x[m, 0], x[m, 1], s=16, c=color, label=f"класс {label}", alpha=0.85)
        ax.set_title(titles[name], fontsize=11)
        ax.set_xlabel("X1")
        ax.set_ylabel("X2")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_boundary(x, y, predict_fn, path: Path, title: str) -> None:
    x_min, x_max = x[:, 0].min() - 0.25, x[:, 0].max() + 0.25
    y_min, y_max = x[:, 1].min() - 0.25, x[:, 1].max() + 0.25
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 280), np.linspace(y_min, y_max, 280))
    grid = np.c_[xx.ravel(), yy.ravel()]
    zz = predict_fn(grid).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    ax.contourf(xx, yy, zz, levels=[-1.5, 0, 1.5], colors=["#f5d0cb", "#d6e6f5"], alpha=0.95)
    ax.contour(xx, yy, zz, levels=[0], colors="#2c3e50", linewidths=1.0)
    for label, color in ((-1, "#c0392b"), (1, "#2980b9")):
        m = y == label
        ax.scatter(x[m, 0], x[m, 1], s=22, c=color, edgecolors="white", linewidths=0.3, label=f"класс {label}")
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("X1")
    ax.set_ylabel("X2")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_curves(runs: list[dict], path: Path, title: str, field: str, ylabel: str, xlim=None) -> None:
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    for run in runs:
        series = run[field]
        label = f"{run['activation']}, {run['optimizer']}" if "activation" in run else run["optimizer"]
        ax.plot(range(1, len(series) + 1), series, label=label, linewidth=1.4)
    ax.set_xlabel("Эпоха")
    ax.set_ylabel(ylabel)
    if xlim is not None:
        ax.set_xlim(*xlim)
    ax.set_title(title, fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, frameon=False, loc="center right" if xlim else "best")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_acc_bars(nn0: list[dict], nn1: list[dict], path: Path) -> None:
    labels = [f"{r['activation']}\n{r['optimizer']}" for r in nn0]
    acc0 = [r["accuracy_final"] for r in nn0]
    acc1 = [r["accuracy_final"] for r in nn1]
    idx = np.arange(len(labels))
    width = 0.38
    fig, ax = plt.subplots(figsize=(9.4, 4.2))
    ax.bar(idx - width / 2, acc0, width, label="nn_0", color="#1f4e79")
    ax.bar(idx + width / 2, acc1, width, label="nn_1", color="#c0392b")
    ax.axhline(0.6, color="#7f8c8d", linestyle="--", linewidth=0.8, label="доля класса 1 в nn_1 (0.60)")
    ax.set_xticks(idx)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_title("Один нейрон: точность по активациям и оптимизаторам", fontsize=12)
    ax.legend(fontsize=8, frameon=False, ncol=3)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def neuron_predict_fn(model: SingleNeuron, mu, sigma):
    def predict(grid: np.ndarray) -> np.ndarray:
        xz = (grid - mu) / sigma
        xt = torch.tensor(xz, dtype=torch.float32)
        return predict_classes(model, xt).astype(float)

    return predict


def mlp_predict_fn(model: MLP, mu, sigma):
    def predict(grid: np.ndarray) -> np.ndarray:
        xz = (grid - mu) / sigma
        xt = torch.tensor(xz, dtype=torch.float32)
        model.eval()
        with torch.no_grad():
            pred = torch.where(model(xt) >= 0, 1.0, -1.0).numpy()
        return pred

    return predict


def public_run(run: dict) -> dict:
    skip = {"model", "history_loss", "history_acc", "history_train", "history_val"}
    out = {k: v for k, v in run.items() if k not in skip}
    return out


def experiment_neurons(datasets: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict:
    activations = ["sigmoid", "tanh", "relu"]
    optimizers = {
        "sgd": [0.1, 0.5],
        "momentum": [0.05, 0.2],
        "adam": [0.01, 0.05],
        "rmsprop": [0.01, 0.05],
    }
    summary = {}
    kept_models = {}

    for name in ("nn_0", "nn_1"):
        x_raw, y = datasets[name]
        xz, mu, sigma = standardize(x_raw)
        runs = []
        for activation in activations:
            for opt_name, lrs in optimizers.items():
                for lr in lrs:
                    run = train_neuron(xz, y, activation, opt_name, lr)
                    run["mu"] = mu.tolist()
                    run["sigma"] = sigma.tolist()
                    runs.append(run)
                    print(
                        f"{name} {activation:7} {opt_name:8} lr={lr:<4} "
                        f"ep={run['epoch_best']:3} best={run['accuracy']:.3f} final={run['accuracy_final']:.3f}"
                    )
        chosen = best_by_group(runs)
        overall = pick_overall(chosen)
        if name == "nn_0":
            x_a, y_a = datasets["nn_0a"]
            xa = (x_a - mu) / sigma
            extra = accuracy_of(overall["model"], torch.tensor(xa, dtype=torch.float32), y_a)
        else:
            extra = None
        summary[name] = {
            "n": int(len(y)),
            "counts": {str(int(c)): int((y == c).sum()) for c in (-1, 1)},
            "runs": [public_run(r) for r in chosen],
            "best": public_run(overall),
            "holdout_accuracy": extra,
        }
        kept_models[name] = (overall, mu, sigma, x_raw, y, chosen)
    return summary, kept_models


def experiment_mlp(x_raw: np.ndarray, y: np.ndarray) -> tuple[dict, MLP, np.ndarray, np.ndarray]:
    xz, mu, sigma = standardize(x_raw)
    idx = np.arange(len(y))
    tr, va = train_test_split(idx, test_size=0.2, random_state=SEED, stratify=y)
    grid = []
    configs = []
    for hidden in ([8], [16], [32], [16, 16], [32, 16]):
        for activation in ("relu", "tanh"):
            for opt_name, lr in (("adam", 0.01), ("momentum", 0.1)):
                configs.append((hidden, activation, opt_name, lr))

    best = None
    for hidden, activation, opt_name, lr in configs:
        run = train_mlp(xz[tr], y[tr], xz[va], y[va], hidden, activation, opt_name, lr)
        row = public_run(run)
        row["hidden"] = hidden
        # accuracy на обучающей части в точке лучшей эпохи пересчитываем по сохранённым весам
        train_acc, train_loss = mlp_accuracy(run["model"], xz[tr], y[tr])
        row["train_accuracy"] = train_acc
        row["train_loss"] = train_loss
        grid.append(row)
        print(
            f"mlp {hidden} {activation:4} {opt_name:8} "
            f"ep={run['epoch_best']:3} val={run['val_accuracy']:.3f} train={train_acc:.3f}"
        )
        rank = (row["val_accuracy"], -row["epoch_best"], -sum(hidden), -row["val_loss"])
        best_rank = None if best is None else (best["val_accuracy"], -best["epoch_best"], -sum(best["hidden"]), -best["val_loss"])
        if best is None or rank > best_rank:
            best = {**row, "model": run["model"], "history_train": run["history_train"], "history_val": run["history_val"]}

    # Повторное обучение на всей выборке. Число эпох снова определяется плато,
    # уже по обучающей выборке: на валидации эпоху не подсматриваем.
    set_seed(SEED)
    final = MLP(best["hidden"], best["activation"])
    opt = make_optimizer(best["optimizer"], final.parameters(), best["lr"])
    criterion = nn.BCEWithLogitsLoss()
    xt = torch.tensor(xz, dtype=torch.float32)
    yt = torch.tensor(to_01(y), dtype=torch.float32)
    full_hist = []
    best_full_acc = -1.0
    best_full_loss = float("inf")
    full_epoch = 0
    full_state = None
    stall = 0
    for epoch in range(1, 501):
        final.train()
        opt.zero_grad()
        loss = criterion(final(xt), yt)
        loss.backward()
        opt.step()
        full_hist.append(float(loss.item()))
        acc, cur_loss = mlp_accuracy(final, xz, y)
        if acc > best_full_acc + 1e-12:
            best_full_acc = acc
            best_full_loss = cur_loss
            full_epoch = epoch
            full_state = {k: v.detach().clone() for k, v in final.state_dict().items()}
            stall = 0
        elif cur_loss < best_full_loss - 1e-4:
            best_full_loss = cur_loss
            stall = 0
        else:
            stall += 1
        if stall >= PATIENCE and epoch >= 60:
            break
    final.load_state_dict(full_state)
    full_acc, full_loss = mlp_accuracy(final, xz, y)
    # Ошибка подобранной модели на отложенных 20% (веса только с train).
    val_model_acc, val_model_loss = mlp_accuracy(best["model"], xz[va], y[va])

    result = {
        "n": int(len(y)),
        "split": {"train": int(len(tr)), "val": int(len(va))},
        "grid": grid,
        "best": public_run(best),
        "val_accuracy": val_model_acc,
        "val_loss": val_model_loss,
        "full_accuracy": full_acc,
        "full_loss": full_loss,
        "full_error": 1.0 - full_acc,
        "full_epoch": full_epoch,
        "full_history": full_hist,
        "selection_history_train": best["history_train"],
        "selection_history_val": best["history_val"],
    }
    return result, final, mu, sigma


def experiment_mnist() -> dict:
    set_seed(SEED)
    transform = transforms.ToTensor()
    train_ds = datasets.MNIST(DATA, train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(DATA, train=False, download=True, transform=transform)
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False)

    model = MnistCNN()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    epochs = 6
    hist = []

    for epoch in range(1, epochs + 1):
        model.train()
        total, correct, loss_sum = 0, 0, 0.0
        for xb, yb in train_loader:
            opt.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            opt.step()
            loss_sum += float(loss.item()) * len(yb)
            correct += int((logits.argmax(1) == yb).sum())
            total += len(yb)
        train_loss = loss_sum / total
        train_acc = correct / total

        model.eval()
        ys, ps = [], []
        test_loss_sum, test_n = 0.0, 0
        with torch.no_grad():
            for xb, yb in test_loader:
                logits = model(xb)
                loss = criterion(logits, yb)
                test_loss_sum += float(loss.item()) * len(yb)
                test_n += len(yb)
                ys.append(yb.numpy())
                ps.append(logits.argmax(1).numpy())
        y_true = np.concatenate(ys)
        y_pred = np.concatenate(ps)
        test_acc = float((y_true == y_pred).mean())
        test_loss = test_loss_sum / test_n
        hist.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc, "test_loss": test_loss, "test_acc": test_acc})
        print(f"mnist epoch {epoch} train_acc={train_acc:.4f} test_acc={test_acc:.4f}")

    cm = confusion_matrix(y_true, y_pred)
    per_class = []
    for digit in range(10):
        support = int(cm[digit].sum())
        hit = int(cm[digit, digit])
        per_class.append({"digit": digit, "support": support, "recall": hit / support if support else 0.0})

    # Фильтры первого слоя и карты признаков для одной семёрки и одной двойки.
    filters = model.conv1.weight.detach().cpu().numpy()[:, 0]
    examples = {}
    found = set()
    for image, label in test_ds:
        lab = int(label)
        if lab in (2, 7) and lab not in found:
            examples[lab] = image
            found.add(lab)
        if len(found) == 2:
            break

    fig, axes = plt.subplots(2, 8, figsize=(9.2, 2.8))
    for i, ax in enumerate(axes.ravel()):
        f = filters[i]
        ax.imshow(f, cmap="gray")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Фильтры первого свёрточного слоя (16 ядер 5×5)", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG / "fig11_filters.png", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 9, figsize=(10.2, 2.8))
    for row, digit in enumerate((7, 2)):
        image = examples[digit].unsqueeze(0)
        with torch.no_grad():
            a1, _a2 = model.maps(image)
        axes[row, 0].imshow(image[0, 0].numpy(), cmap="gray")
        axes[row, 0].set_title(f"цифра {digit}", fontsize=8)
        maps = a1[0].numpy()
        for i in range(8):
            axes[row, i + 1].imshow(maps[i], cmap="gray")
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("Карты признаков после первой свёртки и ReLU", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG / "fig12_feature_maps.png", bbox_inches="tight")
    plt.close(fig)

    # Несколько верных и ошибочных примеров.
    wrong = np.where(y_true != y_pred)[0][:8]
    right = np.where(y_true == y_pred)[0][:8]
    show = list(right[:4]) + list(wrong[:4])
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.8))
    for ax, idx in zip(axes.ravel(), show):
        img, _ = test_ds[int(idx)]
        ax.imshow(img[0].numpy(), cmap="gray")
        ok = y_true[idx] == y_pred[idx]
        ax.set_title(f"истина {y_true[idx]}, прогноз {y_pred[idx]}", fontsize=8, color="#1e7a46" if ok else "#a12622")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Примеры классификации на тесте MNIST", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG / "fig13_mnist_examples.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ep = [h["epoch"] for h in hist]
    ax.plot(ep, [h["train_loss"] for h in hist], label="потери train", color="#1f4e79")
    ax.plot(ep, [h["test_loss"] for h in hist], label="потери test", color="#c0392b")
    ax.set_xlabel("Эпоха")
    ax.set_ylabel("Cross-entropy")
    ax.set_title("Обучение свёрточной сети на MNIST", fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig09_mnist_curves.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xlabel("Прогноз")
    ax.set_ylabel("Истинный класс")
    ax.set_title("Матрица ошибок на тесте MNIST", fontsize=12)
    for i in range(10):
        for j in range(10):
            if cm[i, j] == 0:
                continue
            color = "white" if cm[i, j] > cm.max() / 2 else "#1a1a1a"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=6, color=color)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(FIG / "fig10_confusion.png", bbox_inches="tight")
    plt.close(fig)

    n_params = sum(p.numel() for p in model.parameters())
    return {
        "epochs": hist,
        "test_accuracy": hist[-1]["test_acc"],
        "test_loss": hist[-1]["test_loss"],
        "train_accuracy": hist[-1]["train_acc"],
        "per_class": per_class,
        "n_errors": int((y_true != y_pred).sum()),
        "n_test": int(len(y_true)),
        "n_params": int(n_params),
        "architecture": {
            "conv1": "Conv2d 1→16, ядро 5×5, padding 2, ReLU",
            "pool1": "MaxPool 2×2, выход 16×14×14",
            "conv2": "Conv2d 16→32, ядро 5×5, padding 2, ReLU",
            "pool2": "MaxPool 2×2, выход 32×7×7",
            "fc1": "Linear 1568→128, ReLU, Dropout 0.25",
            "fc2": "Linear 128→10",
            "loss": "CrossEntropyLoss",
            "optimizer": "Adam, lr=0.001",
            "batch": 256,
        },
    }


def main() -> None:
    set_seed(SEED)
    FIG.mkdir(exist_ok=True)
    datasets = {
        "nn_0": load_csv(ROOT / "nn_0.csv"),
        "nn_0a": load_csv(ROOT / "nn_0a.csv"),
        "nn_1": load_csv(ROOT / "nn_1.csv"),
    }
    scatter_datasets(datasets, FIG / "fig01_datasets.png")

    neuron_summary, kept = experiment_neurons(datasets)
    for name, fname, title in (
        ("nn_0", "fig02_boundary_nn0.png", "Один нейрон на nn_0"),
        ("nn_1", "fig03_boundary_nn1.png", "Один нейрон на nn_1"),
    ):
        run, mu, sigma, x_raw, y, _chosen = kept[name]
        plot_boundary(x_raw, y, neuron_predict_fn(run["model"], mu, sigma), FIG / fname, title)

    sigmoid0 = [r for r in kept["nn_0"][5] if r["activation"] == "sigmoid"]
    nn1_curves = [r for r in kept["nn_1"][5] if r["activation"] in ("sigmoid", "tanh") and r["optimizer"] == "adam"]
    plot_curves(
        sigmoid0,
        FIG / "fig04_acc_nn0.png",
        "Точность одного нейрона, sigmoid, набор nn_0",
        "history_acc",
        "Accuracy",
        xlim=(0, 30),
    )
    plot_curves(nn1_curves, FIG / "fig05_acc_nn1.png", "Точность одного нейрона, Adam, набор nn_1", "history_acc", "Accuracy")
    plot_acc_bars(neuron_summary["nn_0"]["runs"], neuron_summary["nn_1"]["runs"], FIG / "fig06_acc_bars.png")

    x1, y1 = datasets["nn_1"]
    mlp_result, mlp_model, mu, sigma = experiment_mlp(x1, y1)
    plot_boundary(x1, y1, mlp_predict_fn(mlp_model, mu, sigma), FIG / "fig07_boundary_mlp.png", "Многослойная сеть на nn_1")

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    h = mlp_result["selection_history_val"]
    ax.plot(range(1, len(mlp_result["selection_history_train"]) + 1), mlp_result["selection_history_train"], label="train")
    ax.plot(range(1, len(h) + 1), h, label="validation")
    ax.axvline(mlp_result["best"]["epoch_best"], color="#7f8c8d", linestyle="--", linewidth=0.9, label="лучшая эпоха")
    ax.set_xlabel("Эпоха")
    ax.set_ylabel("BCE")
    ax.set_title("Подбор сети для nn_1: потери на train и validation", fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig08_mlp_loss.png", bbox_inches="tight")
    plt.close(fig)

    mnist = experiment_mnist()

    # Истории обучения в JSON не пишем: для отчёта достаточно сводных чисел.
    payload = {
        "neuron": {
            name: {
                **{k: v for k, v in block.items()},
            }
            for name, block in neuron_summary.items()
        },
        "mlp": {k: v for k, v in mlp_result.items() if k not in ("selection_history_train", "selection_history_val", "full_history")},
        "mnist": mnist,
    }
    (ROOT / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", ROOT / "results.json")


if __name__ == "__main__":
    main()
